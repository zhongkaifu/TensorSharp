# TensorAgent

<p align="center"><a href="https://buymeacoffee.com/zhongkaifu"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="50"></a><br>
<sub>TensorSharp/TensorAgent is free. If you like it, a coffee keeps the work on it going.</sub></p>

A local AI app for **iPhone, iPad, Mac and Windows**. TensorAgent runs TensorSharp
in the app process for text and reasoning, multimodal questions, agentic code and
document work, **Qwen-Image 2.1 image generation and editing**, and **MiniMax-H3
and LTX 2.5 video generation with audio**. Choose a model for the task and use the same composer, saved chats
and artifact links. Image edits support painted selections, protected pixels,
original/result comparison and sixteen optional LoRA plug-ins; MiniMax-H3 clips take two
optional Turbo plug-ins, and Wan 2.2's base TI2V 5B and I2V A14B checkpoints a 4-step speed
plug-in each. The interface is available in [eight languages](#languages).

**Personal knowledge:** open **Menu → Knowledge** to upload documents, datasets,
media or nested folders, and import saved chats with available attachments and produced
files. Browse by filename, path and type, inspect indexed totals and extraction coverage,
rename collections, and explicitly select collections for a chat. Cited source links
open an in-app original/text preview and persist with the conversation; image/video
sources show thumbnails, and code agents can open complete datasets in their private
workspace. See [Reusable knowledge](#reusable-knowledge) and the
[knowledge guide](../docs/knowledge-system.md) for setup and current limits.

**Steer a response:** type and submit a new instruction while the app is reasoning
or answering. The next response uses the conversation, partial output and your
guidance. Stop remains available when the composer is empty.

PDF reading uses the system OCR frameworks on Apple devices. On supported Windows
hosts, TensorAgent automatically prepares the PDF tools and English, Simplified
Chinese and Traditional Chinese language data in its private cache when a PDF
page first needs OCR. Selectable-text PDFs work offline without setup. The Knowledge
panel shows progress and offers **Retry PDF setup** if a download fails; later uses
work offline. English and Simplified Chinese are selected by default; Traditional
Chinese is available through the OCR language option. This setup needs no administrator
rights or package-manager commands, and does not upload your documents. Explicit
OCR executable/data paths or the disabled provider override automatic setup.
The reusable TensorAgent host also supports this setup on Linux; there is no Linux
MAUI application package.

The .NET MAUI project shares its chat page and loopback API across iOS/iPadOS,
Mac Catalyst and Windows WinUI heads. Physical iPhones and iPads use GGML Metal
(`ggml_metal`), Macs use Metal or CPU, and Windows offers CUDA/Vulkan when available,
then CPU. See [On the desktop](#on-the-desktop-macos-and-windows) for platform differences.
The Apple device target is iOS/iPadOS 17.0 or later, arm64; build it with
`TensorSharpAppleTargets=true`.

**Download and install:** follow the **[TensorAgent Desktop user guide](../docs/tensoragent_desktop.md)**
([中文](../docs/tensoragent_desktop_zh-cn.md)) for macOS and Windows packages, model
setup and your first chat. The updated Release Binaries workflow publishes Desktop
DMG/PKG/ZIP and MSI/ZIP assets; historical releases may lack them. iPhone/iPad still
use the [source-build instructions](#build-and-run).

Knowledge, response steering, LTX 2.5 and native skill discovery describe current
source after the `v2026.10.10` tag; use a source build or a package that contains
those changes.

**Model and validation scope.** The catalog starts at the 12 GB system
RAM tier, with larger models requiring higher tiers. Qwen3.8 Flash Next has an
experimental UD-IQ1_M entry from 32 GB and a UD-Q2_K_XL entry from 48 GB,
both with SSD-backed weights and optional vision and draft companions. LTX 2.5
Distilled is experimental at the 48 GB tier, with 43.08 GB of pinned downloads
from Unsloth's ungated repository; its preset needs no Hugging Face account. These eligibility tiers describe physical system RAM,
including unified memory on Apple devices; storage size and GPU VRAM are separate.
Image/video generation has been measured in the Mac app, with no recorded
iOS media generation or Windows image/audio/video generation. The physical-phone run recorded
below is on iOS 26.6.1; iOS 27 has not been device-verified.

Inference runs locally. The code sandbox has no network unless the user grants it.
Apple dictation requests on-device recognition where the selected language supports it;
otherwise Apple's recogniser may process the audio off the device. Windows code execution
requires the explicit **Run without a sandbox** setting.

<p align="center"><img src="../website/assets/screenshots/tensoragent-iphone.png" alt="TensorAgent on an iPhone: Gemma 4 E2B scaled a recipe from 4 to 10 people by running a Python script in the app's built-in Python, and answered with a table" width="300"></p>

<sub>Gemma 4 E2B (Q8_0) in the iPhone 17 Pro simulator, captured on 2026-09-30. The simulator
has no GPU, so the engine runs on `ggml_cpu` there; on an iPhone it uses Metal. The model
wrote a short script, ran it in the app's built-in Python, and answered with the table. The
Mac app is shown under [On the desktop](#on-the-desktop-macos-and-windows).</sub>

## Install TensorAgent Desktop

Open the **[stable v2026.12.09 release](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09)**
and expand **Assets**. The desktop filenames start with `tensoragent-desktop-`,
followed by the release version and platform:

| Computer | Install package |
|---|---|
| Apple Silicon Mac, macOS 14+ | `tensoragent-desktop-<version>-osx-arm64.dmg`: drag TensorAgent to Applications; PKG and ZIP alternatives are available. |
| Windows x64, CPU | `tensoragent-desktop-<version>-win-x64-cpu.msi`: install for your user and open TensorAgent from Start; ZIP is available. |
| Windows x64, compatible NVIDIA GPU/driver | `tensoragent-desktop-<version>-win-x64-cuda.msi`: includes CUDA runtime libraries; ZIP is available. |

Desktop packages carry their .NET runtime and native engine. Windows WebView2 is
a separate prerequisite; Python/Node are optional system tools for skills, rather
than bundled desktop interpreters. The [v2026.12.09 Mac DMG](https://github.com/zhongkaifu/TensorSharp/releases/download/v2026.12.09/tensoragent-desktop-2026.12.09-osx-arm64.dmg) is Developer ID signed, Apple-notarized and
stapled; older builds may be ad hoc signed and are covered in the [installation
guide](../docs/tensoragent_desktop.md#2-install-and-open). Windows installers
remain unsigned.

After opening the app, choose **☰ → Models → Download → Use**, wait for loading,
and type your first message. Model weights are separate downloads, and catalog
eligibility starts at 12 GB physical RAM. Use the [full user guide](../docs/tensoragent_desktop.md)
for storage setup, attachments, permissions, generated files, updates and troubleshooting.

### Release packaging for maintainers

[Release Binaries](../.github/workflows/release-binaries.yml) publishes on a `v<version>`
tag push; a manual run accepts the version without `v` and creates a draft by
default. Packaging accepts three-part numeric versions such as `2.8.6` or
`2026.10.03`, with optional prerelease/build labels, validated by
[the version resolver](../eng/resolve-release-version.py). Calendar tags map to
Windows Installer's limits (`2026.10.03` becomes MSI version `26.10.3`); the complete
release version remains in asset names. The workflow pins .NET SDK 11.0.101,
workload set 11.0.101.1 and Xcode 27.2 for its hosted Mac build, installs both Apple
MAUI workloads for restore, and builds the native macOS engine with a 14.0
deployment floor. Local builds still need Apple workloads made for their installed
Xcode, or for an earlier minor release of the same major, which builds with a warning
(see Build and run).

The [Mac packager](../eng/package-tensoragent-macos.sh) requires a Developer ID
Application signature and Hardened Runtime by default. It notarizes and staples
the app before creating ZIP/DMG/PKG packages, signs and notarizes the DMG and PKG,
staples their tickets, and checks Gatekeeper acceptance before writing checksums.
The ZIP contains the stapled app. Missing credentials or rejected notarization
fail packaging; there is no automatic ad hoc fallback. Follow Apple's
[notarization requirements](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution)
when obtaining Developer ID certificates and a provisioning profile matching the
app's bundle identifier.

Configure these **GitHub Actions repository secrets** before running the Mac release job:

| Secret | Value |
|---|---|
| `TENSORAGENT_MACOS_APPLICATION_P12_BASE64` | Base64-encoded Developer ID Application certificate and private key export (`.p12`). |
| `TENSORAGENT_MACOS_APPLICATION_P12_PASSWORD` | Password for that application certificate export. |
| `TENSORAGENT_MACOS_INSTALLER_P12_BASE64` | Base64-encoded Developer ID Installer certificate and private key export (`.p12`). |
| `TENSORAGENT_MACOS_INSTALLER_P12_PASSWORD` | Password for that installer certificate export. |
| `TENSORAGENT_MACOS_PROVISION_PROFILE_BASE64` | Base64-encoded Developer ID provisioning profile for TensorAgent. |
| `TENSORAGENT_MACOS_NOTARY_APPLE_ID` | Apple Account used for notarization. |
| `TENSORAGENT_MACOS_NOTARY_APP_PASSWORD` | App-specific password for that account. |
| `TENSORAGENT_MACOS_TEAM_ID` | Developer Program team ID matching both certificates and the provisioning profile. |

The workflow imports certificates into a temporary keychain, derives signing
identities from them, installs the provisioning profile, stores notarization
credentials, and removes the temporary keychain and profile after the job.
Notarization diagnostics are workflow artifacts, separate from release assets.
These settings apply to future successful release runs; this source change does
not establish that a signed replacement DMG has already been published.

For a local distribution build, install the same certificates and profile, then
publish with their identity and profile UUID. Replace the sample version and build
number with the values for your release:

```bash
export MACOSX_DEPLOYMENT_TARGET=14.0
export TENSORAGENT_APPLICATION_IDENTITY="Developer ID Application: Your Name (TEAMID)"
dotnet publish TensorAgent/src/TensorAgent.Maui/TensorAgent.Maui.csproj \
  -c Release -f net11.0-maccatalyst -r maccatalyst-arm64 --self-contained true \
  -p:Version=2.8.6 -p:ApplicationDisplayVersion=2.8.6 -p:ApplicationVersion=1 \
  -p:TensorSharpAppleTargets=true -p:CreatePackage=false \
  -p:UseHardenedRuntime=true \
  -p:CodesignKey="$TENSORAGENT_APPLICATION_IDENTITY" \
  -p:CodesignProvision="DEVELOPER_ID_PROFILE_UUID" \
  -p:CodesignEntitlements=Platforms/MacCatalyst/Entitlements.plist

# Store the notarization credentials in Keychain; enter the app-specific password when prompted.
xcrun notarytool store-credentials TensorAgent \
  --apple-id "your-apple-account@example.com" --team-id TEAMID
export TENSORAGENT_INSTALLER_IDENTITY="Developer ID Installer: Your Name (TEAMID)"
export TENSORAGENT_NOTARY_PROFILE=TensorAgent
bash eng/package-tensoragent-macos.sh \
  TensorAgent/src/TensorAgent.Maui/bin/Release/net11.0-maccatalyst/maccatalyst-arm64/TensorAgent.app \
  2.8.6 artifacts
```

The packager requires `TENSORAGENT_APPLICATION_IDENTITY`,
`TENSORAGENT_INSTALLER_IDENTITY` and `TENSORAGENT_NOTARY_PROFILE`. For a custom
keychain, also set `TENSORAGENT_SIGNING_KEYCHAIN`, store the notary credentials in
that keychain with `notarytool store-credentials --keychain`, and pass its path as
`CodesignKeychain` when publishing.

To produce only a DMG while resuming an existing app ZIP notarization submission,
use the [DMG finalizer](../eng/finalize-tensoragent-dmg.py). Supply the matching
Developer ID Application-signed app and stored notary profile; no Developer ID
Installer certificate is needed:

```bash
python3 eng/finalize-tensoragent-dmg.py \
  --app "/path/to/TensorAgent.app" --version "<version>" \
  --identity "Developer ID Application: <name> (<team-id>)" \
  --notary-profile "<stored-profile>" \
  --app-submission-id "<existing-submission-uuid>" \
  --output artifacts/tensoragent-dmg-final --timeout 48h
```

Keep the output directory after a timeout: its receipts and checkpoints allow
you to rerun the same command to resume. The finalizer promotes the DMG and writes
its checksum only after notarization, stapled-ticket validation and Gatekeeper
checks pass for both the app and disk image.

Use `--ad-hoc` only for local packaging tests, as the fourth argument after the
output directory: `bash eng/package-tensoragent-macos.sh APP VERSION artifacts --ad-hoc`.
It accepts a local ad hoc bundle, skips distribution signing, notarization and
Gatekeeper acceptance, and emits a warning. These test packages can trigger the
same macOS warning when copied to another machine; do not publish them as a
Gatekeeper-ready release.

The [Windows packager](../eng/package-tensoragent-windows.ps1) and
[WiX generator](../eng/generate-tensoragent-wix.py) validate a self-contained
publish folder and create unsigned MSI/ZIP packages, including per-user
installation and a Start menu shortcut.
Each release includes `SHA256SUMS-tensoragent-desktop-<version>-<variant>.txt` and
`tensoragent-desktop-<version>-<variant>-BUILD.txt`. BUILD records the unchanged
upstream ggml revision and actual packaging checks: Mac signatures/architecture,
notarization/stapling and Gatekeeper checks for distribution packages, archive
structure, Windows ZIP/MSI payload hashes, and package checksums. Ad hoc packaging
skips notarization and Gatekeeper acceptance; those checks must be recorded as skipped.
Those checks do not establish clean-machine installation, GUI launch, model
inference, GPU coverage or benchmark results. Keep any additional generated
validation evidence under ignored `docs/validation/` or `artifacts/`.

## What it does

**Chat with the desktop's capabilities, on a page built for a thumb.** The app
ships its own page — `src/TensorAgent.Maui/wwwroot/index.html`, bundled as
`webui/` and served from the loopback host. It is not the desktop page: that one
is laid out for a mouse and a wide window, and no amount of injected CSS turns it
into a phone UI. One row of chrome, everything reachable at the bottom next to
the keyboard, a layout that follows `visualViewport`, a single `+` sheet for
Photo / Camera / Video / File, and reasoning collapsed behind a disclosure.

Press **Enter** to send and **Shift+Enter** for a new line. Enter used to confirm an
IME composition does not send. While a response is running, typing a new instruction
changes the composer action to **Steer response**; send it to interrupt the current
producer and start a response from the conversation, saved partial output and new
guidance. Cleanup of the old generation/tool work finishes before the next producer
starts, and rapid guidance messages are preserved in order. With an empty composer,
the button remains **Stop**; a bare Enter does not stop the turn. The server Web UI
and interactive CLI support the same workflow; redirected CLI input remains sequential.
After a text turn, the answer shows its token count, elapsed time and tokens per second,
plus prompt/KV reuse when reported and a stopped/truncated marker when applicable.
Those statistics are saved with the conversation and return when it is reopened;
image/video turns do not show the placeholder zero-token counters.

While an answer streams, the chat follows it only while you are at the bottom. Scroll up
(a drag, a wheel, a key) and it stays where you put it for the rest of the answer, with
a **↓** button above the composer to jump back to the newest line; coming back to the
bottom by hand follows again too. The answer paints at most once per display frame, and
only the paragraph still being written is redrawn, so a long reply costs no more to
show at its end than at its start (a spoken reply's audio is queued as it arrives, before
any of that). The bundled Web UI follows the reader the same way.

**Spoken replies.** With a model that speaks loaded (LFM3-Omni and its projector, which carries
the speech decoder, or Sophon-Realtime, whose talker comes with it), the composer shows a
**Speak replies** switch and, when the model has more than one, a voice picker. A reply sent with
it on is spoken while it is written: the page plays the speech chunks as they arrive (the audio
starts from the tap that sends, as WebKit requires; a reply
plays as playback, so the iPhone's Silent mode does not mute it and other audio pauses until the reply
has played, and it resumes after a call, Siri or a trip to the background interrupts it) and
**Stop speaking** silences it; the finished reply keeps a player and **Save audio**, which goes
through the app's save picker like a picture's **Download**. The WAV is saved with the conversation
and plays again when it is reopened, and the next turn carries the reply back by its id, so the
host reuses its cached prompt. A spoken turn is the turn the app runs without the switch: reasoning,
skills, the on-device code tools (Python, files in the conversation's workspace) and every tool
round run as usual, and the model's own voice speaks the answer text of each round as it is written (the
text before a tool call while the tool runs); reasoning, tool calls, tool output, code blocks and
tables are not read aloud. If the speech stops, the answer still completes and a note under it says
so. It speaks the language the message is written in. A spoken turn's prompt is the text turn's, so
switching Speak replies on or off in a conversation keeps reusing its cached prompt. See [API_EXAMPLES.md → Spoken replies](../TensorSharp.Server.Host/API_EXAMPLES.md#spoken-replies-speech).

**Voices from recordings.** With Sophon-Realtime loaded, **＋ My voice** beside Speak replies makes a voice for replies and calls
from 3 to 12 seconds of a recording. Record it there or choose a file, name the voice, and confirm that it is your own or
that its speaker allowed you to use it: use only your own voice, or one whose owner agreed. The recording is not kept. The
voice is a list of numbers in `voices.json` in the app's data folder, and the same dialog deletes it. The one you pick stays
picked after the next launch. See
[API_EXAMPLES.md → Voices from recordings](../TensorSharp.Server.Host/API_EXAMPLES.md#voices-from-recordings-v1audiovoices).

**Voice calls.** With a model that hears and speaks loaded, a telephone button beside the message box calls the chat's agent
([Voice calls](../docs/voice_calls.md)). A live conversation on `/v1/realtime` is the voice; it hands work to the agent, whose
turns are the chat's own, and the page (`voice.js`, shared with the desktop server's) carries the messages between the two.
The conversation keeps what was said, the tasks and their answers.

- **Sound.** WebKit gives a page of a Mac Catalyst app no microphone, so on the Mac, iPhone and iPad the app provides one and
  the loudspeaker (`CallDevice`, on `AVAudioEngine` with the system's voice processing, which cancels the echo): the page
  opens `/api/agent/sound`, a WebSocket of 24 kHz PCM16 both ways on which the app also says how much was heard. On Windows
  the page uses WebView2's microphone.
- **Resources.** While a call is on, the app keeps the model loaded, and on a phone the screen on. After the model is loaded
  the app reads what every call begins with, so that the first answer does not wait for it.
- **Tests.** A build with `-p:TensorAgentTestHooks=true` (never for an app that is given to anybody) and
  `TENSORAGENT_PAGE_DRIVER=FOLDER` in its environment is driven by scripts in that folder and hears recordings instead of the
  microphone: `eng/voice/call.mjs --browser app` holds calls in it ([eng/voice](../eng/voice/README.md)).

What is shared is the API, not the document. The routes under the page —
`/api/chat`, `/api/models`, `/api/voices`, `/api/voice/call`, `/api/chat/add`, `/api/sessions`, `/api/upload`, `/api/skills`,
`/api/image-edit`, `/api/video-generate` — are bound to the same
`WebUiChatService` and `SkillsService` the desktop server binds, so streaming,
tool progress, reasoning blocks, skill steps and artifact links behave
identically. The main things the desktop page has that are not here: the phone
page draws no sub-agent progress panel (it ignores the `agents` field of
tool-progress frames, and only names the sub-agent tools in words — "Starting
sub-agent", "Waiting for sub-agents", "Messaging sub-agent", "Stopping sub-agent",
"Checking sub-agents", or "Preparing …" while the call is being written). Image and
video requests use the same composer: load Qwen-Image 2.1, MiniMax-H3 or LTX 2.5,
then describe the result or attach guidance. LTX image guides expose clip-length,
frame-position and strength controls. Media requests run through `/api/chat` (`ImageTurns`,
`VideoTurns`; see "Pictures" and "Videos" below). So `/api/image-edit` and
`/api/video-generate` are bound, but nothing on the page calls them, and
`/api/image-generate`, the route the desktop page uses for text-to-image, is not bound
at all. The app's own client is appended as one script tag at request time; the page
file itself is never forked.

**A built-in model catalog.** Downloadable checkpoints cover TensorSharp’s supported
chat, image and video generation families, with the exact byte size and SHA-256 of
every file. Models are offered in phone/tablet and desktop/workstation memory tiers.
Downloads
resume from a kept `.part` after an interruption, are verified before use, and
belong to the APP rather than to the screen that started one — see "Downloads"
below. Bonsai 2 27B is the one entry that needs the 16 GB tier (iPads and Macs)
rather than a 12 GB phone: TensorSharp repacks its PTQ1_0 weights losslessly to
GGML Q2_0 at load (about 29% more payload), so the 5.95 GB download occupies about
7.7 GB of anonymous memory, which with the K/V cache and compute buffers exceeds
the roughly 8.5 GB a 12 GB iPhone grants. The PQ2_0 file (7.21 GB) holds the same
ternary weights and repacks to about the same size, so the entry downloads the
smaller PTQ1_0 file. See the [Bonsai2 card](../docs/models/bonsai2.md).
Qwen3.8 27B and the two Muse-Glimmer 30B releases are models a phone could run only at one or two bits,
offered at three and four bits where the memory exists; Qwen-Image 2.1 makes and edits pictures, and
Qwen-Image 2.1 Turbo, the same model distilled to 8 steps, does it in about a fifth of the
time, its transformer at four bits or, closer to full precision, eight (with the same 4-bit
text encoder either way); the single MiniMax-H3 entry carries both denoisers
and makes short videos with their own soundtrack; and MiniMax-H3-Image, its DiT without the
audio stream, makes and edits pictures in six steps with the same text encoder (shared on
disk), at four bits from 32 GB or eight from 48 GB. Its license excludes the United States,
the European Union, the United Kingdom and the Republic of Korea and asks for MiniMax's
authorization past USD 1 million of revenue or for a hosted service, so the Models page shows
its terms, summarized in the interface language and in full, and downloads it only after the
user accepts them; the acceptance is kept per entry and license revision, and a changed
license asks again ([the model guide](../docs/models/minimax-h3-image.md#tensoragent)). Video Studio switches between first/last-frame and reference modes without
reloading the shared model. **LTX 2.5 Distilled** adds text/image-to-video with
48 kHz stereo audio, first/last frames and multiple image keyframes; its experimental
48 GB entry includes the custom Gemma 4 prompt encoder and two-stage upscale recipe.
Qwen3.8 Flash Next, a 125B mixture of experts (about 6B
active per token), has two catalog quantizations. UD-Q2_K_XL starts at the
48 GB system RAM tier; in the recorded Mac run, with the upload of October, the engine kept 18.3 GB of its 78.9 GB
package resident and read the rest from SSD as tokens needed it. UD-IQ1_M starts at an
experimental 32 GB system RAM tier. Both variants offer an optional BF16 vision
projector for images/video frames and a shared Q8_0 MTP draft head. Its three weight shards need 68,007,094,938 bytes of storage (68.01 GB), or
68,914,637,882 bytes (68.91 GB) with the projector. Both entries download the publisher's upload of 2026-11-13; a complete
installation of the one before it stays in use and is not fetched again (delete the model and download it to change). SSD paging allows these packages to
exceed RAM; the engine plans expert placement for the available accelerator memory.
See [The desktop's larger models](#the-desktops-larger-models) for the historical Mac measurements.

| Model | Modalities | Required artifact(s) | Minimum system RAM tier | Source |
| --- | --- | --- | --- | --- |
| Gemma 4 E2B (Q8_0) | text, image, audio, video | download: 4,967,491,520-byte main GGUF + 557,368,096-byte projector; 97,817,696-byte draft optional | 12 GB | `ggml-org/gemma-4-E2B-it-GGUF` |
| Gemma 4 E4B (IQ4_XS) | text, image, audio, video | download: 4,715,416,704-byte main GGUF + 559,874,816-byte projector; 98,653,280-byte draft optional | 12 GB | `unsloth/gemma-4-E4B-it-GGUF` + `ggml-org/gemma-4-E4B-it-GGUF` (projector and draft) |
| Bonsai 2 27B (PTQ1_0) | text; image with optional projector | download: 5,946,648,928-byte main GGUF; 629,246,976-byte projector optional | 16 GB | `prism-ml/Ternary-Bonsai-2-27B-gguf` |
| Qwen3.5 9B (IQ4_XS) | text; image and video with optional projector | download: 5,168,653,536-byte main GGUF; 918,166,080-byte projector optional | 12 GB | `unsloth/Qwen3.5-9B-GGUF` |
| LFM3 1.7B (Q4_K_M), experimental | text, thinking, tool calls | download: 1,099,627,808-byte main GGUF (the file of [`lfm3-1.7b.json`](../config/lfm3-1.7b.json)) | 12 GB | `LiquidAI/LFM3-1.7B-GGUF` |
| LFM3-Omni 2B (Q4_K_M), experimental | text, image, video, audio in; spoken replies | download: 1,099,630,080-byte main GGUF + 506,842,528-byte projector (the files of [`lfm3-omni-2b.json`](../config/lfm3-omni-2b.json)) | 12 GB | `LiquidAI/LFM3-Omni-2B-GGUF` |
| Sophon-Realtime 4B Flash (Q8_0), experimental | text, speech in; spoken replies in Chinese and English | download: 4,280,405,184-byte main GGUF + 394,515,320-byte ear + 3,857,413,744-byte talker + 682,293,092-byte speech decoder + four voices of 8,320 bytes (9.21 GB in all; the files of [`sophon-realtime-4b-flash.json`](../config/sophon-realtime-4b-flash.json)) | 24 GB | `Xylolabs/Sophon-Realtime-4B-Flash-GGUF` + `adventists-ai/Sophon-Realtime-4B-Flash-MLX` (ear and voices) + `adventists-ai/Sophon-Realtime-4B-Flash` (talker) |
| Sophon-Realtime v2 29B (Q4_K_M), experimental | text, image, speech in; spoken replies in Chinese and English; thinking, tool calls | download: 16,742,037,536-byte main GGUF + 779,718,278-byte ear + 921,497,224-byte picture encoder + 3,857,413,776-byte talker + 682,293,092-byte speech decoder + the talker's vocabulary, 4,448,672 bytes in two files (22.99 GB in all; the files of [`sophon-realtime-v2-29b-q4.json`](../config/sophon-realtime-v2-29b-q4.json)) | 48 GB | `adventists-ai/Sophon-Realtime-v2-29B-GGUF` + `adventists-ai/Sophon-Realtime-v2-29B-MLX` (ear) + `adventists-ai/Sophon-Realtime-v2-29B` (picture encoder, talker) |
| Qwen3.8 27B (UD-IQ3_XXS) | text; image and video with optional projector | download: 10,934,860,704-byte main GGUF; 931,146,432-byte BF16 projector and 1,143,006,816-byte DFlash2 Q4_K_M drafter optional (the files of [`qwen3.8-27b-metal-dflash2.json`](../config/qwen3.8-27b-metal-dflash2.json)) | 32 GB | `unsloth/Qwen3.8-27B-GGUF` + `z-lab/Qwen3.8-27B-DFlash2-GGUF` |
| Muse-Glimmer 1.5 30B (INT4 as Q4_K) | text; image and video with optional projector | download: 15,686,273,440-byte main GGUF; 1,664,293,760-byte projector and 1,883,980,192-byte DFlash 2 drafter optional (the files of [`muse-glimmer-1.5-30b.json`](../config/muse-glimmer-1.5-30b.json)) | 32 GB | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| Muse-Glimmer 30B (UD-Q4_K_XL) | text; image with optional projector | download: 15,878,222,368-byte main GGUF; 2,051,685,088-byte projector optional | 32 GB | `unsloth/Muse-Glimmer-30B-GGUF` |
| Qwen4 35B-A3B (UD-Q4_K_XL) | text; image with optional projector | download: two shards of 24,719,106,144 and 11,520,258,240 bytes (36.24 GB; the second is the n-gram table, read from SSD on demand); 899,283,200-byte projector and 431,126,016-byte DFlash2 Q8_0 drafter optional (the files of [`qwen4-35b-a3b.json`](../config/qwen4-35b-a3b.json)) | 48 GB | `unsloth/Qwen4-35B-A3B-GGUF` + `maternion/Qwen4-35B-A3B-DFlash2-GGUF` |
| Mistral 5 Nano 95B-A7B (UD-IQ2_XXS) | text; image with optional projector | download: 26,760,020,512-byte main GGUF; 3,375,479,264-byte BF16 projector and 1,119,685,744-byte DFlash2 drafter (safetensors, with its 1,234-byte `config.json`) optional (the files of [`mistral-5-nano.json`](../config/mistral-5-nano.json)). The weights and the drafter come under a licence with [conditions](../docs/models/mistral5.md#licence) | 48 GB | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` + `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` |
| Qwen3.8 Flash Next (UD-Q2_K_XL) | text; images/video with optional projector | download: four shards of 10,946,618, 49,732,486,272, 1,037,181,344 and 28,800,138,432 bytes (79.6 GB); 907,542,944-byte projector and 2,786,568,256-byte shared MTP head optional | 48 GB | `unsloth/Qwen3.8-Flash-Next-GGUF` |
| Qwen3.8 Flash Next (UD-IQ1_M) | text; images/video with optional projector | download: three shards of 10,946,618, 39,196,009,888 and 28,800,138,432 bytes (68.01 GB total); 907,542,944-byte projector and 2,786,568,256-byte shared MTP head optional | 32 GB, experimental | `unsloth/Qwen3.8-Flash-Next-GGUF` |
| Qwen-Image 2.1 (Q4_K_M) | text or a photo in, a picture out | download: 4,189,343,904-byte DiT + 5,027,784,800-byte Qwen3-VL-8B text encoder + 675,509,688-byte VAE + 1,159,029,824-byte vision projector | 24 GB | `Abiray/Qwen-Image-2.1-GGUF` + `Qwen/Qwen3-VL-8B-Instruct-GGUF` + `Comfy-Org/Qwen-Image-2.1` |
| Qwen-Image 2.1 Turbo (Q5_K_S) | text or a photo in, a picture out, in 8 steps | download: 4,501,948,224-byte DiT, plus the same three companions as Qwen-Image 2.1 (6.9 GB), linked from it when installed | 24 GB | `unsloth/Qwen-Image-2.1-Turbo-GGUF` + the Qwen-Image 2.1 companions |
| Qwen-Image 2.1 Turbo (Q8_0) | text or a photo in, a picture out, in 8 steps | download: 7,640,860,480-byte DiT, plus the same three companions | 32 GB | `unsloth/Qwen-Image-2.1-Turbo-GGUF` + the Qwen-Image 2.1 companions |
| MiniMax-H3 (Q4_K) | text, first/last-frame photos, or up to nine reference photos/recordings; attached videos continue from their last frame; a video with soundtrack out | download: both denoisers (11,420,663,904 and 11,381,096,544 bytes) + shared Qwen3-VL-32B text encoder, video/audio VAEs and three tokenizer files (24.0 GB); 8 files total, about 46.8 GB | 32 GB | `unsloth/MiniMax-H3-GGUF` + `MiniMaxAI/MiniMax-H3` (tokenizer files) |
| MiniMax-H3-Image (Q4_K_M) | text, or up to 16 photos and what to do with them, in; a picture out, in 6 steps | download: 12,721,119,968-byte DiT + 1,168,505,312-byte image VAE + MiniMax-H3's Qwen3-VL-32B text encoder and three tokenizer files (18.2 GB, linked from the MiniMax-H3 entry when installed); about 32.1 GB. **Its license terms are shown and must be accepted before the download** | 32 GB | `unsloth/MiniMax-H3-Image-GGUF` + `Comfy-Org/MiniMax-H3-Image` (VAE) + the MiniMax-H3 companions |
| MiniMax-H3-Image (Q8_0) | the same, the DiT closest to full precision | download: 22,026,760,928-byte DiT + the same companions; about 41.4 GB. License accepted before the download, as above | 48 GB | the same |
| LTX 2.5 Distilled (UD-Q4_K_XL + BF16) | text or image keyframes in; video with 48 kHz stereo audio out | five pinned files, 43,077,008,276 bytes (43.08 GB): distilled denoiser, custom Gemma 4 12B prompt encoder, video/audio VAEs and x2 latent upscaler; ungated downloads | 48 GB, experimental | `unsloth/LTX-2.5-GGUF` |

Additional entries in [ModelCatalog.Extended.cs](src/TensorAgent.Core/Catalog/ModelCatalog.Extended.cs)
cover Gemma 4 26B/31B, Qwen 3.5/3.6, GPT-OSS, DeepSeek V4.1 Flash 1214,
GLM 5.2/5.3/5.3 Flash, Nemotron, Mistral 3, Hunyuan translation, DiffusionGemma,
and Wan 2.1/2.2 (including Turbo and dual-expert variants). Each includes every
required shard and network; supported vision and speculative companions are optional.
Qwen3.8 27B and Muse-Glimmer 1.5 offer DFlash2 and Muse-Glimmer 1.0 offers DFlash. Wan downloads its UMT5
encoder, matching VAE and, for A14B, both denoisers. DiffusionGemma’s optional
vision tower is a safetensors shard rather than an mmproj GGUF.

These additions are **experimental**: published file identities and catalog wiring
have been checked, but their RAM tiers are conservative estimates, not new app/device
benchmarks. See the [model cards](../docs/models/README.md) for supported backends and
actual inference coverage. DeepSeek V4.1 Flash 1214 uses seven `UD-Q2_K_XL` shards
(334.79 GB) with Q5_K Engram. Its optional `mmproj-BF16.gguf` enables image understanding,
and its optional Q8_0 DSpark drafter enables speculative decoding. Nemotron audio needs
a separately converted tower.
Embedding encoders are served through TensorSharp’s embedding API/configs, not selected
as conversation models in TensorAgent. The catalog chooses representative quantizations
for the supported model families, rather than listing every publisher’s quantization.

Each chat entry separates the **model context** (combined input and output limit)
from the **device default** used when TensorAgent loads it. The Models page labels
both; the catalog API exposes `modelContextLength` and `defaultContextLength` (the
legacy `contextLength` still means the load default). Decoders with growable caches
default to the checkpoint's window: **1,048,576** tokens for Qwen4-35B-A3B, Mistral 5 Nano and Muse-Glimmer 1.5,
**262,144** for Qwen3.8 Flash Next, and **131,072** for Gemma 4 E2B/E4B. These
limits are not eager allocations: a large-window load starts with at most **2,048**
KV cells and grows on demand. The GLM 5.x and DeepSeek V4.1 entries keep their device
limits instead: TensorAgent does not try to reserve their full window on a smaller
system (the `glm-dsa` native executor sizes resident storage from the requested context).

On macOS an advanced override is `contextLength` in
`~/Library/Application Support/TensorAgent/settings.json` (0 = use the default;
restart the app after editing). It cannot exceed the verified model window.
**Reply output limit** only sets how many new tokens may be generated. Even with a
full logical window, very long requests need enough runtime memory and longer
prefill; the default is not a full-window benchmark. Each entry also carries a K/V cache
precision, which the "KV cache precision" setting overrides unless the entry keeps its own
(Gemma 4, Mistral 5, Qwen4 and Qwen3.8 Flash Next keep FP16), and its model card's
sampling values (for Bonsai 2 27B, the publisher's thinking-mode recommendation:
temperature 1.0, top-k 20, top-p 0.95, min-p 0.05; for Qwen3.8 Flash Next, the
`general.sampling` values its GGUF carries: temperature 1.0, top-k 20, top-p 0.95,
min-p 0). The Bonsai 2 card is marked Experimental: Bonsai2 has not been validated on
iOS. Both Qwen3.8 Flash Next entries are Experimental and read most of their weights
from SSD: how fast they answer depends on the available page cache and the SSD. Both
support thinking, load a 262,144-token logical context by default, and use
`LeanCaches` to limit the app's initial allocation. Their K/V cache is FP16 whatever
the setting says. Their license is
[Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE).
The `qwen3.8-flash-next-iq1m` entry was validated through TensorAgent's catalog load
path (`AgentAppHost.UseModel`) and Web UI HTTP/SSE on Windows with an RTX 3080 Laptop
GPU (16 GB VRAM) and 32 GB system RAM. Text, image description and continuations
completed; the 496-token image answer exactly matched the prior server answer, and
the complete 1,115-token image follow-up reused 2,494 of 2,508 prompt tokens. This run
used FP16 K/V, a 32,768-token context, lean caches and speculation disabled.
The default n-gram speculation setting was also enabled through the real settings
route for two short arithmetic turns: both returned `4` at EOS, with 69 of 89
prompt tokens reused on the follow-up.
The Windows Release app was built and its eight embedded catalog translations verified
against source. These checks do not cover WinUI clicks, Mac/Metal, CPU-only devices,
or performance comparisons between quantizations. Generated evidence is kept in
ignored `docs/validation/tensoragent-qwen-iq1m/`.

The Models page groups entries into expandable model families. Search shows matching
models directly, ranked by relevance, and accepts names, sizes, quantizations,
capabilities, and companion names such as `mmproj` or `dflash`. **Can run here**
filters by the device's memory tier; **Downloaded** shows installed weights. Clear
search to return to the previous expanded families, or use the selected-model shortcut
to find the current model. Downloads keep progressing while their family is collapsed
or a different search is shown. A hidden download finishing does not interrupt browsing.

The list includes every entry, but only one that fits the device's memory tier
can be loaded: an entry that needs more is shown greyed, marked "Too big" with both
numbers, rather than hidden. Bonsai 2 27B needs the 16 GB tier, Sophon-Realtime 4B, Qwen-Image 2.1 and its
Q5_K_S Turbo the 24 GB tier, Qwen3.8 27B, both Muse-Glimmer 30B entries, the 8-bit Turbo, MiniMax-H3, the 4-bit
MiniMax-H3-Image and Qwen3.8 Flash Next UD-IQ1_M the 32 GB tier, and Qwen4 35B-A3B, Mistral 5 Nano, Sophon-Realtime v2 29B,
Flash Next UD-Q2_K_XL and the 8-bit MiniMax-H3-Image the 48 GB tier. Larger entries
use workstation tiers up to 512 GB; the card shows the requirement. Eligibility uses system RAM on both Mac and Windows;
it does not certify every backend or device at that tier. For an installed model
whose optional projector is missing, **Add vision** downloads just the projector.
**Add draft** independently downloads its optional speculative model. Adding a companion
to the selected model reloads it so the new file is used; speculation still follows the
Speculative decoding setting and the engine’s backend/sampler capability checks.

**When an entry moves to a newer release of a file**, a model that is already installed
keeps working. The entry lists the earlier releases that still serve (`CatalogFile.Earlier`),
so the app neither calls the model incomplete nor downloads gigabytes again for weights that
answer the same. An optional companion is offered in its newer release instead: the button
then reads **Update draft**, the installed one serves until it is pressed, and its file is
deleted once the new one is complete.

**Pictures.** With Qwen-Image 2.1 loaded, a message is a description of a picture, or,
with a photo attached, what to change about it. A follow-up with no attachment is read
against the pictures already in the chat: it can change one of them ("make it brighter"),
ask for a new picture, or ask for another version of the last one, which repeats that
picture's request with the next seed. A change is made at the default seed, like an edit of
an attached photo: the engine keys an edit's noise to its pictures, so changing a picture
never restarts from the noise it was drawn from, which made Qwen-Image 2.1 retrace it
instead of following the instruction. When the conversation's shape does not settle which,
the image model's own Qwen3-VL language model is asked, with lettered options built from
the chat's structure rather than from phrase lists: first what to do, one option per kind,
then, for a change in a chat with several pictures, which picture. An answer to the first
within 0.15 of a tie makes the turn ask with buttons, but Qwen3-VL-8B has not been that
unsure in testing: on 14 follow-ups written to be ambiguous its smallest lead was 0.24, so
it never asked. What corrects a wrong reading in practice is the other reading the newest
picture offers. When the model cannot be asked, the newest picture is changed and the
caption says the turn guessed. The first question costs about 0.85 s on an M5 Pro (the
text encoder and one short pass per option, so that each option is shown at every position
once), the second about 0.6 s. Each picture says what it was made from, and the newest one
offers the other reading (**Make a new picture instead** / **Change the previous picture
instead**), which redoes that turn in place. It is the same `/api/chat` turn, under the
same turn manager and transcript, as an answer: the page shows the denoising steps,
refreshing one picture in place from the small previews the engine sends, and the finished
picture stays in the saved chat. The app asks for 1024x1024 at the model's own 40 steps,
rather than its native 2048x2048, which has four times the image tokens. An edit comes
back at the size of the picture it changes, sampled at that picture's shape at this area
(or at its own area when it lies between 1 megapixel and this area) and resized to it, so changing a change, or a selection edit of a large photo,
does not shrink the picture.

For a local edit, choose **+ → Photo**, attach photos, and choose **Select area**
beside any thumbnail above the message box, before sending. Saving a selection makes
that photo the **Editing target** and moves it first; the other photos remain attached
as references. Each photo remembers its own selection while you prepare the draft.
Cancelling the editor or a failed save keeps the previous target. Removing the target
leaves other saved selections inactive; choose **Adjust** and save to apply one. You can
paint and save the selection before loading a model. To apply the edit, load
**Qwen-Image 2.1**, describe what to change, and send. If another model is selected,
the saved selection shows **Open Models** and keeps the draft until Qwen is loaded.
The shared desktop and mobile editor supports mouse, touch and stylus,
brush and eraser, undo/redo, invert, pan and zoom. Pink marks editable pixels; the
exported grayscale mask uses white for edits and black for protected pixels. Edge
softness fades inward, so it never expands the selected area. **Process selected
region only** reduces model work for small selections, with less surrounding context.
The result keeps the source dimensions and exact protected RGBA pixels. Each message
edits one target; only its selection is sent and saved with the conversation.
**Compare original** toggles the result, and **Edit again** restores the target,
selection, references, other attachments and instruction. The browser editor has no
fixed megapixel or per-side limit; available browser memory and canvas support
determine the practical maximum image size.
HEIC/HEIF photos use a full-resolution PNG for editing and comparison while their
small preview remains in the attachment list. Reattach older HEIC/HEIF uploads if
the editor asks for a full-resolution source.

**LoRA plug-ins.** With a compatible Qwen-Image 2.1 model (or MiniMax-H3 or Wan 2.2, see below) loaded, the **LoRA plug-ins**
button above the message box opens its compatible adapters in one tap. The model details
sheet keeps the same shortcut; both hide when the loaded model has no supported LoRAs.
The existing side menu is unchanged. Search filters the list locally, and the composer
shows the selected adapters. The catalog contains sixteen Qwen-Image LoRAs, two MiniMax-H3 Turbo plug-ins, MiniMax-H3-Image's pDMD 2-step (linoyts; pictures and edits in 2 steps at about 1 MP, the area a turn then asks for; the engine's other MiniMax-H3-Image configs, akhaliq's ComfyUI conversion and a style adapter, are for the CLI and server only, decision D7) and Wan 2.2's Turbo 4-Step and Lightning 4-Step. Each is pinned to a commit and a SHA-256 in `LoraCatalog` and downloaded on its
own, 80-690 MB (1.38 GB for MiniMax-H3's, 332 MB for Wan's Turbo and 2.45 GB for its Lightning pair), into `Library/Caches/TensorAgent/loras/<id>/`. A switch turns one on, a
slider sets the strength of a style or an edit (10-150%), and Remove deletes the files and
turns it off. Speed plug-ins (Viggle Turbo, 6 steps; Pruna 6-Step, and its Upsampled form for short
descriptions; Pruna 8-Step; Pruna 5-Step; Fun-Acc 4-Step) replace the model's 40 steps with their own schedule, so only one can be on and
turning on another turns it off. Styles (Film Stills, Grainscape, Casual Phone Photo, Quality Fix) apply to every
picture. Edits (Detail Enhancer, Natural Exposure, Object Remover, Object Mover, Anime
Consistency, Voxel Style) apply only when a photo is attached, and the sheet shows the phrase a request
needs for the ones trained on one. The choice is saved (`imageLoras` in the settings) and
applies from the next picture, never to one being drawn, and the progress line names what
the picture is drawn with ("Drawing with Viggle Turbo + Film Stills… step 3 of 6"). Object
Remover works only at the model's own 40 steps, so a speed plug-in sits out the edits it
applies to; on its own example photos it removed both marked cats but none of the marked
cars, which is why its row says to check the result. A plug-in that is on but whose files
have gone refuses the picture with the reason rather than drawing without it, and its row
keeps the switch that turns it off. Most are under the Qwen Research License
(non-commercial), Anime Consistency is Apache-2.0, and the authors of Quality Fix, Detail
Enhancer and Casual Phone Photo state none; each row says which.

**Qwen-Image 2.1 Turbo.** The Turbo entries' GGUFs identify only their architecture and have the base
model's tensors, so each entry declares that it is Turbo (`CatalogModel.ImageVariant`,
published to the engine as `TS_QWEN_IMAGE_VARIANT` with its companions) and every picture
samples Turbo's own 8-step schedule at CFG 1, whatever the file is called. Turbo is
step-distilled already, so the LoRA sheet does not offer it a speed plug-in: while a Turbo
entry is loaded the sheet lists only compatible plug-ins: Film Stills,
Grainscape, Casual Phone Photo, and Voxel Style. Casual Phone Photo uses strength 0.8 and
the `lbxstyle` trigger; Voxel Style uses strength 1 with an attached photo and the
instruction `Transform the image into a voxel style`. Both keep Turbo’s eight steps.
Film Stills, Grainscape, Casual Phone Photo and Voxel Style were image-tested on the
Unsloth Q5_K_S file. Q8 shares their architecture and adapter mapping, but its
adapter-specific output and latency have not been separately tested. See the
[validation scope](../docs/models/qwenimage21.md#lora-plug-ins-on-turbo).
A plug-in turned on for Qwen-Image 2.1 that does not apply to Turbo stays saved
and sits out Turbo's pictures, which the log says for each one ("Viggle Turbo sits out:
Qwen-Image 2.1 Turbo is step-distilled already", "Detail Enhancer sits out: not validated on
Qwen-Image 2.1 Turbo"). The picture planner, the Qwen3-VL scoring and edits that keep the source size work
on Turbo unchanged: `ImageTurnsRealModelTests.AFollowUpChangesThePictureTheModelReadItAs`
passed on the AD-Q4_K transformer on an M5 Pro (2026-10-09), drawing the 1024x1024 picture from
words in 73.5 s (325 s at the base model's 40 steps in that test's recorded runs), planning
"make it brighter" with the image model's own Qwen3-VL in 0.9 s, and making the edit at the
picture's own size in 102.6 s. The Turbo entries' tiers come from the CLI's peak footprint of
an edit at 1248x832: Q5_K_S peaked at 14.43 GB and Q8_0 at 15.14 GB over two
fresh-process runs (2026-10-18), plus the resident weights.

Measured in the Release app on an M5 Pro, 1024x1024 (`TENSORAGENT_IMAGE_BENCH`): a picture
from words took 321.5 s at the model's 40 steps and 58.3 s with Viggle Turbo, applying it
included; 58.8 s with Viggle Turbo and Film Stills, and 60.4 s with Viggle Turbo, Quality Fix
and Grainscape. Applying a new set took 0.3 s for one or two plug-ins and 1.3 s for those
three, and a set that does not change costs nothing. In the Debug build Pruna 8-Step took
79.0 s, Pruna 5-Step 53.6 s and Fun-Acc 4-Step 44.7 s, and an edit of a 1253x836 photo (made
at 1248x832) 406.2 s, 86.5 s with Viggle Turbo. (Those are an earlier runtime's
times. In the CLI of 2026-12-26 such a picture takes 195 s at 40 steps, 35 s with Viggle Turbo
or either Pruna 6-Step, and 45 s with Pruna 8-Step:
[the plug-ins side by side](../docs/models/qwenimage21.md#lora-performance).) A plug-in makes
each step 5-6% dearer, whatever its rank: by the engine's own step timer, a step took 7.8 s
without plug-ins, 8.2-8.3 s with any one of them, 8.3 s with two and 8.4 s with three. (A few-step schedule's whole
picture costs a little more a step than that, because most of its steps also decode a
preview.) Before this was fixed, applying plug-ins took 19-31 s in the Release app and 0.6 s
in the CLI: on Mono, TensorPrimitives' generic vector operators ran hundreds of times slower
than on CoreCLR, so `QwenImage21LoraSet` now uses plain loops. Without plug-ins the Debug
app's picture is bit-identical to the one it made before plug-ins existed, and with them it
is pixel-identical to the CLI's `--lora` run on the same files. The Release build's pictures
differ from those by at most 2 levels in 3% of pixels without plug-ins and 5 levels in 5% of
pixels with Viggle Turbo and Film Stills: Mono's LLVM code generation rounds some arithmetic
differently, plug-ins or not.

**Video Studio.** Open the shared Studio from chat or beside a video artifact to
keep imported/generated assets in an editable project. The timeline, reviewed
agent proposals, undo/redo, packages and background jobs share the WebUX Studio
implementation. Generate starts from a description; a first frame and a last
frame are each optional and are picked from the library's thumbnails, and the
filled slots set the mode (none is t2v, a first frame i2v, a last frame alone or
with a first fl2v). Timed keyframes and identity references (ref) are the other
uses of photos. What can be used follows the loaded checkpoint. A long video is
made as a chain (**Continue from last frame**, then **Add after**), and reference
photos beside the frame slots keep a character in a new shot (no installed model
also starts on a pinned frame with them, and the form says why). Desktop composition and frame stills use
operator-installed FFmpeg. Where Studio runs without media subprocesses (iOS,
and Mac Catalyst, which .NET reports as iOS), it says that generation, taking
frames from videos, import and export are unavailable and keeps project review
and editing. See the [user guide](../docs/video-studio.md#generation-modes) and
[actual validation and limitations](../docs/video-studio-validation.md).

**Videos.** With MiniMax-H3 or LTX 2.5 loaded, attaching a video continues the new take
from that clip's exact last frame; a second clip's last frame becomes the new take's end.
Photos remain frame guides, and MiniMax-H3 reference mode still supports reference photos
and recordings. Video Studio can switch H3's photo modes without reloading the host model.
It is the same `/api/chat` turn again
(`VideoTurns`): the page names each stage ("Reading the description…", "Filming… step N
of 20 · about X min left", "Developing the frames…", "Adding the sound…", "Saving the
video…"), then plays the clip inline and looped, with its sound (an AAC track inside the
MP4), and the clip stays in the saved chat. Attached clips continue from their exact last
frame; MiniMax-H3 reference mode accepts photos and sound recordings. Unsupported media
combinations and documents are refused before generation. For MiniMax-H3, the app asks for
22 frames (0.92 s at 24 fps) and the model's own 20
steps, as the shipped `config/minimax-h3-*.json` do, at 640x384 (or that area at the
photo's shape, 608x416 for a 3:2 photo), in chat and in Studio. For a photo that is
smaller than the server and CLI now use: they size a keyframe by MiniMax's 768p recipe
(1152x768 for a 3:2 photo), which keeps small faces from smearing at several times the
cost, and the app stays on the compact canvas until that size's peak memory is measured
on its 32 GB tier. On an M5 Pro the app made a clip
from words in 150.0-152.9 s, one from a photo in 216.5-223 s and one around a reference
photo in 199-210 s. Longer clips cost more than in proportion, because every
step attends over the whole clip: in the CLI 22 frames took 147.7 s, 39 frames 278.5 s
and 56 frames 424.4 s. A reference gives a subject's look and the description puts them
in the scene, so say who or what is in the shot: a description that said only "the
subject of the picture" produced a garden with nobody in it. The denoisers' license, the
MiniMax H3 Community License excludes the EU, the UK, the Republic of Korea and the US
from its territory, as the catalog note says; the Qwen3-VL text encoder is Apache-2.0.

**MiniMax-H3 Turbo.** The LoRA sheet offers MiniMax-H3 (FL2VA mode only; reference mode
takes none) two speed plug-ins from `lightx2v/Minimax-h3-Turbo`, Apache-2.0, 1.38 GB each:
LightX2V Turbo 8-Step and 4-Step, a clip in 8 or 4 steps instead of 20 on the schedule in
the engine's own `config/lora/minimax-h3-fl2v-turbo-*.json`, applied per clip in chat and in
Studio, which follows the same choice. The app never asks for steps, a flow shift or a
sampler, so the plug-in's contract holds, and the progress line names it ("Filming with
LightX2V Turbo 8-Step… step 3 of 8"). One can be on at a time, beside any Qwen-Image speed
plug-in. They were trained at 768p; a photo turn stays on the compact canvas above. The
4-step plug-in's schedule is inferred (the publisher states none for that version) until it
is validated. No app timings with them are recorded yet.

**Wan 2.2 speed plug-ins.** The LoRA sheet offers the base **Wan 2.2 TI2V 5B** entry
**Turbo 4-Step** (Kijai's rank-64 extraction of the TI2V 5B Turbo distillation,
`Kijai/WanVideo_comfy`, 332 MB; its publisher states no license) and the base **Wan 2.2 I2V
A14B** entry **Lightning 4-Step** (`lightx2v/Wan2.2-Lightning`, Seko-V1, Apache-2.0).
Lightning is a pair, one adapter for each of the model's two experts: one switch downloads
both files (1.23 GB each) and applies both, each with the engine config that names its
expert (`config/lora/wan-2.2-i2v-a14b-lightning-high.json` and `-low.json`). Either makes a
clip in 4 steps with guidance off, instead of 50 (TI2V 5B) or 40 (A14B) steps with CFG: the
recipe in the engine's own config. Chat sends Wan no steps or CFG, so that recipe applies.
Studio follows the same choice; it defaults its steps and guidance to the recipe and still
lets a request change them, as for a distilled checkpoint. The plug-ins run unmerged and cost
6-13% a step on an A40 against the same checkpoint without them
([the Wan card](../docs/models/wan.md#lora-plug-ins)). The catalog's merged **TI2V 5B Turbo**
and **I2V A14B LightX2V** entries need no plug-in and are faster, so the sheet offers them
none. A choice made for another Wan entry sits out the clip and says why ("Turbo 4-Step sits
out: Wan 2.2 TI2V 5B Turbo is step-distilled already"; "Lightning 4-Step sits out: made for
Wan 2.2 I2V A14B"). Turbo and Lightning never share a model, so both can be on, each applying
to its own model's clips. On an A40 (ggml `bb877c0`), the specs the app's own planner
(`LoraSelection.Plan`) hands the engine from its store make the same frames, bit for bit, as
the CLI's config spelling, on `ggml_cuda` and `cuda`. That covers TI2V 5B Q8_0 with Turbo at
1280×704×49 (t2v and i2v) and I2V A14B Q4_K_M with Lightning at 640×384×17 (i2v), each in 4
steps. They are the frames the engine's LoRA validation measured. No run in the app's own
window (iPhone, iPad, Mac or Windows) is recorded, and Metal is not validated.

**LTX 2.5.** The experimental **LTX 2.5 Distilled** entry uses the same composer,
saved chat and inline video/audio result. Its default preview is 17 frames at 24 fps,
with 1024×1024 output, eight ancestral Euler steps at half resolution, x2 latent
upscaling and three refinement steps at CFG 1. Attach a first image, first/last
images, or up to sixteen keyframes. With image guides attached, the composer offers
preview, 1.4 s, 4 s and 5 s lengths plus each image's frame position and strength.
These images guide moments in the clip. An attached video continues from its exact last
frame. Identity references require a separate IC-LoRA checkpoint; audio references are not
available in this preset. Read the [LTX 2.5 guide](../docs/models/ltx-2.5.md)
for conditioning limits, startup recipes, recorded app-route checks and the latest
measured CLI quality and performance. Existing MiniMax app timings above do not measure LTX or the latest
MiniMax engine changes.

**Many chats, kept, and one tap away.** The Web UI holds its history in the page and
nowhere else, which is fine for a desktop tab and useless on a phone that is suspended
and killed constantly. Transcripts are written on the host side instead, indexed, and
resumable: opening a saved chat re-renders it through the page's own bubble builders and
continues it, in place, without reloading the page.

The menu is a drawer from the LEFT edge and the saved chats are IN it, newest first —
not a row called "Chats" leading to a second screen. A chat someone has already had is
the thing the menu is opened for; a bottom sheet fits five rows and could only ever
offer the word. "All chats" is still there for renaming and deleting.

**Multi-modal input.** Photos, camera capture, video and files reach the same chat
service the paperclip's `/api/upload` reaches, so a native attachment and an in-page one
are the same thing by the time a message is sent — but the native ones are handed to it
DIRECTLY rather than posted over the loopback socket. The round trip was moving a file
this process already had, to a server inside this same process, through a hand-written
multipart parser; when the parser dropped a body the answer was "no file was uploaded"
and it named none of the five places that could have happened. HEIC works, which matters
because it is the iPhone camera's default format — and so does a photo that arrives with
no file extension at all, which is what iOS's picker actually hands over
(`UploadNaming`).

**Share into TensorAgent from other apps.** “Ask TensorAgent” is an iOS Share
extension for Safari, Photos, Mail, Messages, Files, Reddit, and any other app that
offers text, links, webpages, images, movies, audio, PDFs, or supported text/code documents. It copies the
share into a private App Group envelope, preserving large files with file-to-file I/O,
and TensorAgent imports those files through the same `/api/upload` service as every
other attachment. Safari also runs the bundled preprocessing script so an on-device
model receives the visible article text and selection, not only a URL it cannot fetch.

The normal result is an unsent draft in the chat composer:
`What can you tell me about this?` followed by the shared content, with shared files
shown as attachment chips. Existing draft text and attachments are preserved. The
share sheet offers prompt presets. Every separate share action is queued as its own
durable envelope and opens its own fresh chat after the preceding share is sent or
removed; independent shares are never combined into one composer or conversation.
Sharing never sends a model turn automatically: the user can review/edit the draft,
press Send, or remove the visible shared-item chip to discard the durable handoff and
its staged files.

The envelope is atomic and durable across a cold launch, app suspension, WebView
reload, or import failure. Merely showing the draft does not delete it; it is atomically
acknowledged only after the user sends and the accepted turn is written to the
conversation store (or explicitly discards it). iOS does not permit a general Share
extension to launch or foreground its containing app. If notification permission was
already granted, the extension posts a content-free “Shared item ready” notification
that opens TensorAgent with one tap; otherwise it confirms the save and asks the user
to open TensorAgent. The app consumes the inbox at launch and on every foreground.
Likewise, pressing Copy alone does not address an app and cannot wake TensorAgent;
use the source app's Share action and choose “Ask TensorAgent.” No private responder
chain or sensitive custom-URL fallback is used.

**Voice, by gesture.** Hold the message box for half a second and the composer
becomes one large hold-to-talk button; hold it, speak, release, and the transcription
lands in the message box for you to read before sending. A keyboard button beside it
goes back to typing. Recognition is Apple's, asked for on-device wherever the
language supports it.

iOS recognises ONE language per session and cannot detect which is being spoken, so
the chips beside the button choose it — and "Auto" means the first of *your* preferred
languages this device can recognise, not the region your phone formats dates in.
Those are different things, and the difference is not subtle: a phone set to the United
States reports `en_US` however many languages its owner has added, and an English
recogniser does not fail on Mandarin — it succeeds, and hands back the sounds
romanised.

**A live sign that it is working, and a trace of what it did.** A turn can spend a
minute between the question and the first word of the answer — reading a skill, writing
a program, running it — and for all of that the reply bubble is empty. Two things fill
it, both on by default:

- *What it is doing now.* A strip pinned directly ABOVE the message box names the step
  ("Running code… 12s", the seconds ticking) and shows the last three lines of whatever
  the model is producing: its reasoning, the command it is typing, or that command's
  output as it prints. Pinned, because a turn's activity starts at the top of the turn
  and by the time a program has been run the answer is streaming several screens below
  it — so the one question the user has ("is it stuck?") was the one thing they had to
  scroll away from the answer to find out. Above rather than below, because the
  composer is anchored to the bottom of the screen: growing it upwards leaves the box
  the thumb aims at exactly where it was.
- *What it has done.* One line per finished step, kept — `Reading skill ·
  documents · SKILL.md`, `Running code · python3 -c "from datetime…" · 3s`,
  with a red dot when a step failed — and a link for every file a script produced,
  rendered from the frame that reports it rather than from the model remembering to
  mention it. The desktop page deletes its activity block and keeps no history; on a
  phone that trace IS the answer to "what did it just spend a minute on".

The whole of the reasoning stays one tap away in the collapsed box above.

Tapping a link to a file the model's code produced opens it natively: Quick Look
(`QLPreviewController`) for anything it can render, the share sheet for anything
else (`FilePresenter`). The page hands the tap to the app because the WebView cannot
open it — the artifact route serves program-written files as attachments, and a
WKWebView with no download delegate drops those.

**A generation that starts repeating itself is stopped, and the stop is named.** A
4-bit model writing a long block of XML inside a script fell into `","+","+","+"`
and produced it 230 times over five and a half minutes, ending only when Stop was
tapped: the repetition penalties are deliberately off for code (they corrupt
legitimately repetitive structure), the reply limit was hundreds of thousands of
tokens, and a loop never reaches end-of-sequence. The engine now watches every
generation for an exact loop — a unit of at most 64 tokens, repeated at least eight
times and over at least 128 tokens — and ends it with the finish reason
`repetition` (`RepetitionGuard`). A loop can also have a long unit. On
TensorSharp.Server, LFM3-Omni 2B wrote an `apply_patch` file that repeated one
16-line block 520 times, 115,498 tokens in 17 minutes. With the phone's
262,144-token limit that would be hours. So a block of up to 4,096 tokens counts
too, once the copies are identical for at least 4,096 tokens and number at least
four. Output that repeats its structure but changes something in every copy is
never stopped: CSV rows, tables, lists, getters, sections with the same headings.
A tool-calling turn then tells the model what
repeated and how often, runs nothing from that round, and lets it try once more,
differently; a plain answer ends with a one-line note instead of a wall of the
same phrase.

**One row of chrome, and everything else in the menu.** The composer is a "+", the
message box and Send — nothing else. Reasoning is a Settings choice ("Show reasoning by
default"), Skills is a ☰ menu item beside Chats and Models, and the dictation language
appears only in voice mode. Each was a permanent control for something decided rarely,
on the one row a phone composer has.

**In the user's language.** The interface (the chat page, the native screens, the
messages the host sends and the share extension) is in English, Simplified Chinese,
Traditional Chinese, Japanese, Korean, Spanish, French and German. A first launch uses
the first of the system's preferred languages that the app has, or English if it has none
of them. Settings > Language changes it at once, without a restart. The choice is saved
(`uiLanguage` in `settings.json`) and used from then on, and "System" goes back to
following the system. The model is not told: it answers in whatever language you write
to it; system prompts, tool descriptions and tool results stay English. Share presets
and their draft messages use the interface language. The chat retains unsent text,
attachments and saved image selections while refreshing its language; an upload or a
send awaiting acceptance settles before that refresh.
iOS and macOS show their own texts for the app, such as the permission prompts and the
share sheet's "Ask TensorAgent", in the language the system picks for the app, not the
in-app choice. See [Languages](#languages).

**The answer keeps being written while you are somewhere else in the app.** A
generation belongs to the app, not to the HTTP request that asked for it
(`ChatTurnManager`). This is not a refinement: iOS suspends a WKWebView's content
process the moment its view leaves the window, which is what opening the model list does, so the page stops reading — and a
server that took that as "nobody wants this any more" threw away the minute the user had
just waited. Now the turn runs on, buffers what it produces, and the page ATTACHES to it
again when it comes back, replaying from the first frame; the display is held awake
(unless `keepAwakeWhileGenerating` is off, see Settings below) and a background-task
assertion is taken for as long as the model is working, both driven by
the host's own answer rather than by whichever page happens to be watching. Stopping is
something the Stop button asks for explicitly. The transcript is written by the turn, so
an answer that finishes with nobody reading is still there. Leaving the app itself is
different: iOS forbids GPU work from the background, so the turn pauses while
TensorAgent is not in front and carries on from the same token when it returns (see
"Leaving the APP mid-answer" below).

**The model you last used is loaded at launch.** The app has always remembered the
choice and then done nothing with it until you went back to the Models list and tapped
"Use" again, so every launch began at "No model yet" with a send button that refuses.
The weights are read on a background thread while the page paints, and the header says
"Loading Gemma 4 E2B…" until they are in — which is a different sentence from "no model
has ever been chosen", and asks the user for something different.

**A tool description is read on every turn, so nothing task-specific belongs in one.**
The shell tool's description carried a complete Yahoo Finance screener program for a
while: 3,204 characters of URL, response fields and a ten-row table, added to make one
stock-gainers request come out right. It did, and it also made the model reach for
finance APIs on requests that had nothing to do with finance, because a whole worked
program in a declaration does not read as guidance, it reads as what code here looks
like. What was left was 999 characters that are true of any request: prefer the standard
library for a lookup, write multi-line programs as a quoted heredoc rather than
`python3 -c`, and when a command's output already answers the question, copy it exactly
and invent nothing. The only sentences added since say what this host cannot do — `node`
is a JavaScriptCore layer rather than Node.js, and npm/npx, native executables and
child processes are unavailable — which is just as true of every request here.
Task-specific help belongs in a skill, which is injected only when it
is selected. `AgentAppHostTests` fails if any tool description names a vendor or product
again.

**Every bundled skill reaches the model's catalog.** On 2026-09-08, six of the thirteen
then bundled did not. The catalog was filled in id order under a budget of about a
thousand tokens, the thirteen descriptions came to half again as much, and the alphabet
decided who was cut: `documents` and `research` — the two this app's own router
depends on — were both below the line, while two entries of nearly a thousand
characters each at the head of the alphabet (both unbundled since) took half the
budget between them. A model asked to look something up
listed the skills it could see, found nothing that fetches a page, and refused. The
catalog now SHORTENS entries rather than dropping them, at the longest of a few fixed
lengths where everything fits, and charges for the text it actually emits; a catalog
that already fits is left exactly as it was.

**One compound request is routed, on any subject.** When the skills picker is
untouched (the request sends no `skills` field) and the latest turn has no attachments,
a message that asks for research where it is asked for, not merely named (search,
research, look up, 搜索, 检索, 查找, 调研 …; "our research results" or 搜索引擎 do not
count), and asks to create a deck (create, make, generate … / 生成, 制作 … followed
within 96 characters by pptx, PowerPoint, slides, slide deck, presentation, 幻灯片,
演示文稿 or 演示报告) is routed to the `research` and `documents` skills together. The
search uses the user's own words minus the deck request, at most 384 characters, with
each http(s) URL in them passed as its own argument; the turn is complete only when a
real `.pptx` of at least four slides exists that shows an http(s) URL and cites a
source from `notes.md`. The route needs the network, so with the Network switch off it
is refused before anything runs, with the `network_disabled` notice and a "Turn on
Network" button, and without a usable `skills_run` with `routed_workflow_unavailable`
and "Open Settings". Everything else goes through ordinary skill discovery.

**The sandbox switches take effect now.** "Run code" and "Allow network access" used to
apply "the next time TensorAgent starts", which is honest and useless: leaving an iPhone
app does not restart it, so the real instruction was "force-quit from the app switcher"
and the switch read as one that did nothing — network turned on, `curl` still answering
"network access is disabled by the user". `AgentAppHost.ApplySettings` moves all four
holders together (the runner's options, the installer's standing policy, the shell's
host list, and the terms a skill's scripts are planned against). A command already
running keeps the terms it started with.

**Skills.** Bundled and installed skill directories are discovered automatically — see
"Skills" below for platform requirements. Users can install more from a `.zip` or from
a link — one archive, or a plain-text list of links, one per line — and can remove any
skill, bundled ones included: removing a bundled skill is recorded in
`removed-skills.txt` in the backed-up data directory, so an app update does not bring it
back. Each row in the Skills list has a **Use in this chat** switch and a **Remove
this skill** button, so multiple skills can be managed without opening their details.
The skill name opens its full description. When the Skills master switch is off,
chat switches are disabled, while removal remains available. Failed removals show
an error in the list and keep the skill and its selection intact.

The bundled **find-skills** workflow searches the skills.sh ecosystem from chat.
Ask, for example, "Find a skill for React performance" or "Find, install and use a
skill for this task." With Network enabled, the host offers native `skills_search`
and `skills_inspect` tools; a writable skills directory also enables `skills_install`.
The workflow inspects the candidate's instructions, files, requirements and immutable
Git revision before installing that revision into the app's managed skills directory.
The requesting turn can immediately read and run the new skill. Existing requests
keep their original skill scope, and selecting no skills explicitly disables this
discovery workflow.

These tools work without Node.js, npm or an external installer, including on the
in-process execution path. An installed skill still needs the tools and runtime its
workflow requires: iOS cannot run browser or external CLI workflows, and installation
does not install dependencies or run setup hooks. The host's Network and Run code
settings still apply. Inspecting or installing a package is separate from validating
that its actual task succeeds. ZIP and ZIP/list URL installation remain available in
the Skills sheet.

Validation sampled Gemma 4 E4B Q8_0 on Metal/macOS with temperature 0 and seed 42.
The native discovery/install/read workflow and an upstream helper's `--help` ran
through both server and AgentAppHost. Three of four controlled model tasks passed
their full checks: TensorAgent's HTML task produced a styled link instead of the
requested button, despite completing the tool workflow and saving the artifact.
Earlier stochastic samples also had strict instruction/output failures. The separate
managed probe verified the helper's actual aggregation artifacts. These results cover
only the sampled workflows, with no physical iOS, Windows or native GUI validation;
details and retained failures are in ignored `artifacts/find-skills/summary.json`.

**Code, generated and run.** The agent host's shell tool works here, backed by an
in-process POSIX shell, an embedded CPython 3.13 and JavaScriptCore, because iOS
allows no child processes at all. With "Run code" on, a chat is declared `shell`,
`read_file`, `apply_patch` and `write_file` (which creates a file and refuses to
overwrite one); with skills on, `skills_list`, `skills_read` and `skills_run` as well.

A missing command never ends in "command not found" and nothing else. Installing a
native program is available to nobody here — iOS runs no child processes and will not
execute a binary that was not signed into the bundle — so the shell names what does
work instead: `$(( ))` and `python3` for `bc`, the interpreters for another language,
the fact that `apt`/`brew`/`sudo` have no meaning on this device, and that pure-Python
`none-any` wheels can be installed with `pip` when network access is on. JavaScriptCore's
`node` command is a compatibility layer; it cannot install npm packages or launch
native child processes. The shell also catches a transposed name. This is not
politeness: a dead end is where a model stops using the shell and starts inventing
the answer, which is exactly what one did on a
phone — reaching for `bc` to subtract two dates, being told 127, and finishing the
arithmetic in its head with the wrong number and a formula underneath.

**Sub-agents, on by default, with a switch.** Settings > Sandbox > "Sub-agents"
(`multiAgentEnabled` in `settings.json` and `POST /api/agent/settings`, on by default)
decides whether delegation is offered; every limit stays at the shared defaults
(`MultiAgentOptions`: at most three children running at once, eight per request, two
levels deep, 180 s per child). While it is on, every catalog model renders tool
declarations, so every chat is also offered `spawn_agent`, `wait_agent`,
`send_input`, `close_agent` and `list_agents` — even with Skills and "Run code" off.
Off, those five tools and the coordination prompt are not declared at all, exactly as
on a server started with `--no-multi-agent`. The change applies to the running app
(`ServerHostingOptions.RepointMultiAgent`) from the next message, with no restart; a
turn already delegating finishes under its old terms. Children are read-only: the app
never sets `AllowWorkerTools`, so a worker gets no mutable tools either. Children
use private workspaces with explicitly selected input files. Independent tasks
and permitted tools can overlap; declared dependencies wait for successful
prerequisites, and extra tasks queue within the shared limits. Each child starts
a fresh conversation (the parent's system instructions and its task, not the
parent's transcript) and restores
its own copy of any matching shared-prefix checkpoint rather than sharing KV pages.
The app does not read `TS_NO_MULTI_AGENT`, which only `TensorSharp.Server` reads,
and the phone page never sends `multi_agent: false`; the switch is the way to turn
delegation off. Nor does the page show a sub-agent progress panel (see above). No
latency, memory or quality measurement of delegation on a phone exists; the design and
its limits are in [Multiple agents](../docs/multi_agent.md).

**The first message is as fast as the second, and so is a new chat.** A
conversation's first turn used to forward several thousand tokens — the system prompt,
the tool schemas, the skill descriptions — before the model wrote a character: 0% KV
reuse, and twenty to forty seconds on the phone before the first token. Every later
turn reused 99% of that, so the prompt was never slow; it was paid for once, by the
user. Two things now pay it instead. As soon as the weights are in, the app forwards
that shared prompt on a throwaway one-token request (`AgentAppHost.WarmThePrefixCache`)
while the user is still reading the screen; a real message cancels it and waits for it
to be gone, so nobody ever shares the engine with it — and loses little by doing so,
because the cancelled warm-up's cache stays resident and the message continues from it
at the last chunk boundary (measured with `--delay`: letting the warm-up finish instead
was a wash on both Qwen 3.5 and Gemma 4). And the engine keeps a
**checkpoint** of the model's complete state at the end of that shared prefix — a deep
copy, kept apart from the per-conversation caches and never consumed — so every NEW
chat starts from a clone of it and re-prefills only its own message. That copy is what
makes new chats fast on the two families that could not be served any other way: Gemma
4's sliding-window layers physically hold only the last 512 positions, so the pooled
block cache could restore at most one window, and Qwen 3.5's recurrent state cannot be
rewound at all. Measured with `benchmarks/TensorAgentTtftBench` (below): on Gemma 4 E2B
a new chat went from 1.5 s / 0% reuse to 0.11 s / 99.6% on a Mac; the phone is
expected to follow the same shape, but no per-shape measurement on the phone is
recorded (see "What has not been verified"). Two more turns that used to
re-prefill everything no longer do: a turn after the user tapped Stop (the transcript
now records the tokens the engine forwarded past the last one streamed), and, on Qwen
3.5, a turn after the thinking toggle changed (the two thinking modes rendered through
different code and disagreed from the first tool declaration on; they now share one
renderer, and each answer remembers which mode its prompt ended in).

**A sandbox the user controls.** Two switches, both in Settings, both defaulting to
the safe answer: code execution on, because an agent that cannot act is not an
agent, and network off, because a model that can reach the internet from inside a
sandbox is a different risk entirely. The same section also holds the "Sub-agents"
switch (on by default; see above), and its note reads "Changes here take effect
straight away: the sandbox on the next command the model runs, sub-agents on the next
message." Every setting on that page does something; one that could not be enforced
was removed rather than left there implying it was.

The rest of Settings, with its defaults: the reply output limit (256 to 262,144 new
tokens, 2,048 by default); KV cache precision (FP16, Q8 or Q4, Q4 by default — it
overrides the catalog entry's precision and applies at the next model load, but Gemma 4,
Mistral 5, Qwen4 and Qwen3.8 Flash Next use FP16 whatever it says. On an M5 Pro Gemma 4 E4B and Qwen4
decoded 4 to 11% slower from a quantized cache, which saves little beside their weights, and
Flash Next runs on Qwen4's kernels, and Mistral 5 has no quantized cache; Qwen3.5 9B, Muse Glimmer 1.5 and Nemotron 3.5 Lightning
lost about 1%, so for the others the setting counts); the
tool timeout (10 to 600 s in steps of 10, 120 by default); "Show reasoning by default"
(off); "Reasoning effort" (Model default; Low, Medium, High or Extra high: a new chat
thinks at that level and a saved chat keeps its own — a model whose chat template reads the
level renders it, Qwen 3.5 / Gemma 4 and the like stop reasoning at 1,024 tokens on Low and
4,096 on Medium, and a level changes nothing on a model that does neither; on Model default
Sophon-Realtime v2 stops at 3,072 before each step, for somebody in a call may be waiting for it); "Speculative decoding" (on, applied to the running engine from the next
reply — see "Speculative decoding" below); "Faster edits with small photos" (off: with it on, a
MiniMax-H3-Image edit asks for a 512-pixel reference floor, so a reference photo smaller than 1024
pixels keeps close to its own size; much faster, at some risk to the result — see
docs/models/minimax-h3-image.md, Reference floor); "Download over cellular" (off); and "Include optional files", the
projector and draft head (on). The reply limit and tool timeout apply at once, like the
sandbox switches. Four settings have no control and can be set only in `settings.json`
or through `POST /api/agent/settings`: `networkHosts`, a host allow-list for the
network switch (empty means any host); `contextLength`, an override of the catalog
entry's window (0 keeps it); `keepAwakeWhileGenerating`, which holds the display awake
while the model works (on by default); and `defaultSkills`, the skills preselected for
a new chat (none by default). The Skills master switch is in the page's Skills sheet,
and `imageLoras`, the LoRA plug-ins every picture and clip is made with, is set from the page's
LoRA sheet (see "LoRA plug-ins" above).

**MCP servers and the computer.** ☰ → MCP servers lists the
[built-in catalog](../docs/mcp.md#the-built-in-catalog) and your own servers, with a switch for
each. A phone runs only the remote ones. In the Mac app, **Computer** lets the model use the
programs on the Mac: it reads their windows as text, clicks, types and takes screenshots.
Switching it on makes macOS ask for the permission, which belongs to TensorAgent.app. Until you
give it, the row says what to allow and where. The model cannot use the app's own windows,
password and permission dialogs or password managers, and types nothing into a terminal. See
[Using the computer](../docs/computer_use.md).

**Model download and cache folder.** Settings > Storage shows the full folder path
and lets you save a different absolute path or choose **Use default**. Downloads,
imports, the model catalog and subsequent model loads use this folder, including
after a restart. Files are kept in `<folder>/<catalog-id>/`; existing files stay in
the previous folder, so move those model subfolders yourself if you want to reuse
them at the new location. A loaded model keeps running until you load another one.
Folder changes wait for model loading and are refused while a download or import
is active. The folder must be writable. `GET /api/agent/settings` reports the
effective `modelCacheDirectory`; change it through
`POST /api/agent/settings/model-cache-directory` with
`{"modelCacheDirectory":"<absolute-path>"}` (an empty string restores the default).

## Reusable knowledge

Open **Menu → Knowledge**, create or browse a collection, then choose **Upload files**,
**Upload folder**, or **Add chats**. Folder imports include nested files and preserve
relative paths. The searchable, paginated chat picker can import up to 32 saved chats
with their available attachments and produced files. Both user and assistant messages
are indexed; private reasoning is excluded. Imports are snapshots, and adding a chat
again refreshes its stable source paths without duplicating unchanged files. Missing
files and per-file failures are reported for retry.

Browsing, importing or reindexing a collection does not select it for inference.
Check **Use {collection} in this chat**, or its checkbox in the collection catalog.
Selected chips appear above the composer; a new chat starts with no collections,
and reopening a saved chat restores its selection. Collection totals, filename/path
and type filters, sorting, and pagination help inspect large libraries. Rename keeps
the collection's identity and selections intact.

The default retrieval is local BM25. Optional GGUF embeddings add semantic search,
and bounded reranking can use the loaded chat model. Documents and Office files are
read locally with explicit extraction coverage; PDF OCR uses the providers described
above. A compatible vision model/projector can transcribe visible text and describe
images or up to eight video frames; audio needs an audio-capable model or configured
transcription companion. Media model output is parsed before indexing, excluding
private reasoning and tool framing. Filename/path matches remain searchable without
becoming source text, and explicit media searches prefer relevant original assets.
Unsupported formats or missing capabilities remain metadata-only until reindexed.
Video soundtracks and events between sampled frames are not indexed.

Search results offer **Read surrounding context** and an original/text preview.
An answer's **Retrieved sources** includes only sources cited in the final answer,
using host-verified identities. The same links survive saved-chat restoration and
stream replay; stale or deleted versions fail instead of opening a different source.
Image/video links show thumbnails; supported video previews seek to the retrieved
timestamp. Native downloads present the original through the platform file viewer.
These identities establish the source being opened, not the correctness of every
generated statement.

Knowledge tools can refine a search, expand cited context and open complete originals
in a code agent's private workspace. This allows aggregation over a complete CSV,
while ordinary answer retrieval stays bounded by evidence and tool budgets. The same
core store, supported inference adapters and `/api/knowledge` API serve TensorSharp's
standalone server. See the [knowledge guide](../docs/knowledge-system.md) for format
limits, OCR and embedding setup, API scope, reproducible probes and validation coverage.

## Build and run

Use the .NET 11 SDK selected by the repository’s `global.json`. For Apple app builds, install the matching MAUI workloads in that SDK root and set `DOTNET_ROOT` explicitly if your user-local and system installations differ. The hosted release uses workload set 11.0.101.1 and Xcode 27.2.

The user-local SDK is the one with the MAUI workloads:

```
export DOTNET_ROOT="$HOME/.dotnet"
export PATH="$HOME/.dotnet:$PATH"
```

One-time preparation; all three produce files that are not in git:

```
TensorSharp.GGML.Native/build-ios.sh        # GgmlOps.xcframework (device + simulator)
eng/fetch-python-ios.sh                     # CPython 3.13 for iOS
TensorAgent/scripts/prepare-python.sh       # stage the interpreter and its packages
```

`prepare-python.sh` also runs `TensorAgent/scripts/build-lxml-ios.sh` the first
time, because lxml — which python-docx and python-pptx import at module scope — is
a C extension no index publishes for iOS. That script cross-compiles libxml2,
libxslt and lxml against the embedded CPython for both slices (a few minutes;
needs a host `python3.13`, CMake and Ninja) and drops the wheels into the same
cache the BeeWare wheels come from.

`eng/fetch-python-ios.sh` fetches BeeWare's Python-Apple-support 3.13-b14
(`TENSORAGENT_PYTHON_VERSION`, `TENSORAGENT_PYTHON_BUILD`). The packages
`prepare-python.sh` stages are listed in the script: numpy 2.5.2.post1 and Pillow
10.4.0 from BeeWare's index, lxml 6.1.3 built as above, and the pure-Python pypdf,
openpyxl, et_xmlfile, reportlab, imageio, python-pptx, python-docx, XlsxWriter,
typing_extensions, charset-normalizer and defusedxml, all pinned to a version, plus
certifi and PyYAML, which are not pinned, so each run stages whatever version the
index currently has.
`TENSORAGENT_PYTHON_PACKAGES` adds more pure-Python packages;
`TENSORAGENT_PYTHON_NO_WHEELS=1` stages the standard library only.

Then:

```
TensorAgent/scripts/build-sim.sh            # simulator build
TensorAgent/scripts/run-sim.sh              # install, launch, stream stdout
TensorAgent/scripts/verify-sim.sh           # drive the running app's API from the Mac
                                            # (also takes a DEVICE log: a phone's 127.0.0.1
                                            #  is the phone's, so it skips the API half and
                                            #  checks everything the app logged about itself)
TensorAgent/scripts/build-device.sh          # device build only (SKIP_SIGNING=1: compile/link check)
TensorAgent/scripts/deploy-device.sh         # Debug by default: auto-sign, install, and launch
TensorAgent/scripts/verify-background.sh     # send the app away mid-answer and read what happened
TensorAgent/scripts/verify-share-rule.sh     # check the share extension's activation rule
TensorAgent/scripts/bench-spec-device.sh     # plain vs speculative decoding on the phone
```

`dotnet build TensorSharp.slnx` from the repository root builds the app as well. Once
the rest of the solution has built, `Directory.Solution.targets` builds the Mac app and,
on Apple silicon, the simulator app in a separate `dotnet build`, as `build-mac.sh` and
`build-sim.sh` do (on Windows, the Windows app, as `build-windows.ps1` does). The
simulator app is built for the simulator the SDK picks rather than `build-sim.sh`'s
explicit RuntimeIdentifier; it and its share extension are ad-hoc signed, where
`build-sim.sh`'s extension takes the Mac's team profile if one is installed. On a Mac,
the app build and its workload check try `DOTNET_ROOT/dotnet`,
`~/.dotnet/tensoragent/dotnet`, then `~/.dotnet/dotnet` if the installation has the
solution SDK version. Otherwise they use the solution SDK.

If your solution SDK lacks the Apple workloads, run this once from the repo root
and rerun the original solution build:

```sh
bash TensorAgent/scripts/setup-macos-sdk.sh
dotnet build TensorSharp.slnx -c Release
```

The setup script installs the pinned SDK and both Apple MAUI workloads into
`~/.dotnet/tensoragent` without sudo or replacing the system SDK. It does not install
Xcode, the simulator engine, or CPython. When calling `build-mac.sh` or `build-sim.sh`
directly, set `DOTNET_ROOT="$HOME/.dotnet/tensoragent"` to use this SDK.
`-p:TensorAgentDotnet=/path/to/dotnet` selects another SDK explicitly; its architecture
must match the SDK running the solution. The selected SDK needs the app workloads
and must support the installed Xcode (for Xcode 27.0, workload set 11.0.101.1 supplies
the matching Apple SDKs). Xcode updates itself before Microsoft ships the matching SDK, so
an Xcode a minor release ahead of the SDK (27.1 under the 27.0 SDK) builds with a warning
instead of the SDK's error ([XcodeVersion.targets](src/TensorAgent.Maui/XcodeVersion.targets));
an older Xcode or another major still fails, and `-p:ValidateXcodeVersion=true` on a
`dotnet build` of the app project restores the exact check. The simulator app also needs
the files above. A missing workload
skips the app and a missing file skips that head, each with a warning; any other failure
fails the solution build. `-p:TensorSharpSkipTensorAgentApp=true` leaves the app out.
Running, deploying and verifying still go through the scripts.

`deploy-device.sh` selects the only connected physical iPhone, an installed
`Apple Development` identity, and a compatible provisioning profile. If more
than one phone or identity is available, set `DEVICE_ID` or `CODESIGN_KEY`;
`CODESIGN_PROVISION` can likewise override profile selection. The app's App ID needs
the Increased Memory Limit and Extended Virtual Addressing capabilities, which every
device build requests (`Platforms/iOS/Entitlements.plist` and `Entitlements.Share.plist`);
without them profile validation fails. Share-enabled builds
also require the App Group `group.ai.tensorsharp.tensoragent` on both App IDs and an
independent profile for `ai.tensorsharp.tensoragent.share`; override its selection with
`CODESIGN_SHARE_PROVISION`. The containing app's exact profile must never be reused
for the extension. Set `TENSORAGENT_SHARE_EXTENSION=false` only for an intentional
app-only regression build. The install is an update in place, so existing models,
conversations, and settings are retained.
`deploy-device.sh` builds Debug unless `CONFIGURATION=Release` is set, and either way
rebuilds the native iOS xcframework from the current checkout;
set `TENSORAGENT_REBUILD_XCFRAMEWORK=0` only when intentionally reusing it. Before
installing, it checks that the built executable still exports
`TSGgml_IsMetalAvailable`, a sentinel for the engine's `TSGgml_` entry points.

These environment variables drive a Debug build from a script, because neither
`simctl` nor `devicectl` can tap or type:

| | |
| --- | --- |
| `TENSORAGENT_START_PAGE=models` | open a page other than the chat |
| `TENSORAGENT_USE_MODEL=<catalog id>` | load a model, as tapping "Use" would |
| `TENSORAGENT_DEMO_PROMPT=<text>` | type a prompt into the composer and send it |
| `TENSORAGENT_UI_CHECK=1` | drive the composer's gestures and the menu, one line per check |
| `TENSORAGENT_SHARE_CHECK=1` | verify App Group import into an unsent draft, then explicit discard of its durable envelope and staged PNG |
| `TENSORAGENT_OPEN_MENU=1` | leave the menu open, so it can appear in a screenshot |
| `TENSORAGENT_NAV_CHECK=1` | leave the chat mid-answer for `TENSORAGENT_NAV_SECONDS` (15) and report whether the answer carried on |
| `TENSORAGENT_NETWORK_CHECK=1` | flip the network switch both ways and run `curl` after each, then put it back |
| `TENSORAGENT_DOWNLOAD=<catalog id>` | start a download and log it, stopping after `TENSORAGENT_DOWNLOAD_SECONDS` (60) |
| `TENSORAGENT_TTFT_CHECK=1` | four turns through `/api/chat` — first chat, follow-up, new chat, follow-up — with one `ttft` line each (also in `logs/ttft.log`) |
| `TENSORAGENT_BACKGROUND_CHECK=1` | ask the host's own model for a long answer (`TENSORAGENT_BACKGROUND_PROMPT`, `TENSORAGENT_BACKGROUND_TOKENS`, 4096) and trace what happens while the app is away; driven by `verify-background.sh` |
| `TENSORAGENT_PAGE_BACKGROUND_CHECK=1` | the same, through the page and the `TENSORAGENT_DEMO_PROMPT` it sends (`verify-background.sh` with `CHECK=page`) |
| `TENSORAGENT_SPEC_BENCH=1` | the plain-vs-speculative benchmark (`TENSORAGENT_SPEC_BENCH_MODES`, `TENSORAGENT_SPEC_BENCH_TOKENS`, 160); a Release build honours this one, and `TENSORAGENT_USE_MODEL` with it |
| `TENSORAGENT_IMAGE_BENCH=1` | the picture benchmark: `TENSORAGENT_IMAGE_BENCH_RUNS` (2) pictures of `TENSORAGENT_IMAGE_BENCH_PROMPT` through the app's own image turn, with the LoRA plug-ins turned on, one `imagebench` line each (also in `logs/imagebench.log`); a Release build honours this one too, and `TENSORAGENT_USE_MODEL` with it |
| `TENSORAGENT_SKIP_UPLOAD_CHECK=1` | skip the large-upload probe described below |

Two of those exist because the claim they check has no other witness. `TENSORAGENT_NAV_CHECK`
is the only way to see that a generation survives the chat leaving the screen: iOS suspends
a WKWebView's content process the moment its view leaves the window, and nothing off-device
reproduces that. `TENSORAGENT_NETWORK_CHECK` is the only way to see that flipping the
network switch changes what the very next command can do, in one running process — which is
the whole of the bug it guards. A large upload is posted to the app's own `/api/upload` on
every Debug launch for the same reason: the multipart parser's fault only appeared when a
single read filled its buffer, which is what iOS's HTTP client does and no test host did.

A whole round trip on a real iOS runtime is therefore scriptable: link a GGUF into
the app's model directory, launch with `TENSORAGENT_USE_MODEL` and
`TENSORAGENT_DEMO_PROMPT`, and `verify-sim.sh` reads the result out of the log.

A device build additionally needs a signing identity and provisioning profile:

```
dotnet build TensorAgent/src/TensorAgent.Maui/TensorAgent.Maui.csproj \
    -f net11.0-ios -r ios-arm64 -c Release -m:1 \
    -p:TensorSharpAppleTargets=true -p:CodesignKey="Apple Development: ..."
```

`-m:1` keeps the build on one MSBuild node: several referenced projects share one
output directory, and parallel nodes race on its `deps.json`. `build-device.sh`
passes it too, and besides `SKIP_SIGNING` reads, among others listed in its header,
`CODESIGN_KEY`, `CODESIGN_PROVISION`, `CLEAN=1` (a targeted clean first),
`NO_INCREMENTAL=1` and `TENSORAGENT_DOTNET_ARGS` (extra `dotnet build` arguments).

`TensorSharpAppleTargets=true` must be on the command line rather than only in the
csproj: it decides whether `TensorSharp.Models` builds its `net11.0-ios` and
`net11.0-maccatalyst` slices at all, and restore resolves a referenced project's
target frameworks before a `ProjectReference`'s `AdditionalProperties` are applied.
That restore goes to `obj/<host>/apple/` (`Directory.Build.props`), apart from the
desktop build's, so the two do not keep rewriting each other's `project.assets.json`
and recompiling `TensorSharp.Models`. Leave the property off and the referenced projects
fail with NETSDK1004, or quietly use the restore of an earlier build.

Release device builds keep the engine. It is linked statically and reached through
`dlsym`, and the Release build's strip step keeps only the symbols on its list, so
`GgmlExportedSymbols.targets` names each `TSGgml_` export as a `ReferenceNativeSymbol`.
A new native export has to be added there too; `TensorAgentMauiProjectTests` fails when
that list and the native export list disagree.

The app and its share extension target iOS 17.0 (`SupportedOSPlatformVersion` in
their project files), matching the xcframework's `TENSORSHARP_IOS_DEPLOYMENT_TARGET`
(default 17.0) in `build-ios.sh`. The app uses the UIKit scene
lifecycle with a single window (`UIApplicationSceneManifest` in `Info.plist` and
`Platforms/iOS/SceneDelegate.cs`), because a build linked against the iOS 27 SDK crashed
at launch without it. The device run recorded below is on iOS 26.6.1; no run on iOS 27
is recorded.

## On the desktop: macOS and Windows

The same project builds the desktop app. On a Mac it is the Mac Catalyst head
(`net11.0-maccatalyst`): the phone's code, running as a Mac app. On Windows it is the
WinUI head (`net11.0-windows10.0.19041.0`), which only a Windows machine builds. All
three serve the same page from the same loopback host, and share the catalog, the
settings, the conversations and the skills. What differs is everything the phone does
because it is a phone:

<p align="center"><img src="../website/assets/screenshots/tensoragent-mac.png" alt="TensorAgent on a Mac: a saved Qwen-Image 2.1 edit changes the TensorSharp banner background to a starry blue night sky, with Compare original and Edit again controls" width="880"></p>

<sub>A saved Qwen-Image 2.1 (Q4_K_M) edit in the current Mac Catalyst Release app,
captured on 2026-10-02 on an M5 Pro with GGML Metal: “Make the background a deep blue
night sky with stars, keep the text unchanged.” The result is from an earlier run;
Compare original and Edit again remain available. Switch models for text, multimodal
questions, code and document work, or short video with audio.</sub>

| | iPhone and iPad | Mac | Windows |
| --- | --- | --- | --- |
| Engine | `GgmlOps.xcframework`, linked statically | `libGgmlOps.dylib` from `build-macos.sh`, in `Contents/MonoBundle` | `GgmlOps.dll` from `build-windows.ps1`, beside the executable |
| Backends offered | Metal (CPU in the simulator) | Metal, then CPU | CUDA or Vulkan when the engine has it and the machine can run it, then CPU |
| Code execution | in-process shell, embedded CPython 3.13, JavaScriptCore | real `bash`, `python3`, `node` and `npm` processes, each confined by Seatbelt to the chat's folder | real processes, which Windows cannot confine; offered only after **Run without a sandbox** is turned on in Settings |
| Skills | 15 packs admitted by the static `verdicts.json` checks | all 17 source packs; task dependencies still apply | all 17 source packs; task dependencies still apply |
| Engine budget | measured against jetsam (`EngineMemoryPolicy`) | the engine's defaults | the engine's defaults |
| First-launch settings | K/V cache Q4, 2,048-token replies, 120 s per command | K/V cache Q8, 8,192-token replies, 300 s (`AppSettings.DesktopDefaults`) | as the Mac |
| Leaving the screen | the GPU is handed back and the turn waits | the turn carries on; App Nap is held off while the model works | the turn carries on; sleep and power throttling are held off |
| Files | `Library/Application Support`, `Library/Caches` | `~/Library/Application Support/TensorAgent`, `~/Library/Caches/TensorAgent` | `%LOCALAPPDATA%\TensorAgent\Data`, `...\Cache` |

`DeviceClass.Desktop` on `AgentPaths` is the one switch behind the budget and the
first-launch settings; every other host, the validation launcher and the benchmarks
included, stays on `DeviceClass.Phone` unless it asks.

### On a Mac

The Mac head needs the `maui-maccatalyst` workload in the same user-local SDK, and
`maui-ios` beside it, because the project restores both Apple target frameworks
(`dotnet workload install maui-maccatalyst maui-ios`), plus CMake and the Xcode
command-line tools.
Measured here with workload set 11.0.101.1 (MAUI 10.0.110, Mac Catalyst SDK 27.0.10722)
and Xcode 27.0, and with the same SDK under Xcode 27.1, which builds with the warning
described in Build and run. Then:

```
TensorAgent/scripts/build-mac.sh     # CONFIGURATION=Release for an LLVM build (about three minutes)
TensorAgent/scripts/run-mac.sh       # launch from this terminal; stdout also goes to artifacts/tensoragent-mac/app.log
TensorAgent/scripts/verify-sim.sh artifacts/tensoragent-mac/app.log   # recognises the Mac app by its engine line
TensorAgent/scripts/chat-e2e.py artifacts/tensoragent-mac/app.log     # answers, tools, image and audio, with TTFT and decode rate;
                                                                      # pictures and clips with --scenarios (below)
```

The Debug hooks in the table above work the same way: `run-mac.sh` passes the
environment straight through. A model is installed as on the phone, from the Models page,
or by placing the catalog's files under `~/Library/Caches/TensorAgent/models/<id>/`.

With an image or video model loaded, `chat-e2e.py` checks what the model makes instead:
`--scenarios draw,edit` with Qwen-Image 2.1, `film,animate` with MiniMax-H3 (from words,
and from the attached photo as the first frame) and `reference` with MiniMax-H3
References (the same photo as the subject of a new scene). A picture must stream its
steps and end as one PNG of the size it reported; a clip must stream its stages in order
and end as one MP4 the app serves with Range and HEAD, whose video track has the frame
count, rate and size the turn reported and whose sound, inside the MP4 or in a WAV beside
it, is 32 kHz stereo as long as the clip. Either must be in the saved chat.
`--loras id[:strength],...` turns LoRA plug-ins on for `draw` and `edit` through the app's
own route and puts the previous choice back afterwards; each picture must then name the
plug-ins it was drawn with (an edit-only one is not applied to a picture made from words)
and, with a speed plug-in, run its step count. `--draw-prompt`, `--edit-prompt` and
`--edit-photo` replace the default request and photo, for a plug-in that needs its own
phrase or a photo with red boxes on it. An unknown scenario name is an error rather than
a run of nothing that reports success.
`scripts/chat-e2e-selftest.py` runs the clip checks against files it makes itself, with
no app and no model, and reports what this machine cannot run (no cv2, no `afconvert`) as
skipped, never as passed.

- **The engine library is built with the app.** The referenced projects skip their native
  builds for every head, so `TensorAgentBuildDesktopEngine` runs the backend project's own
  incremental `build-macos.sh` before the app is compiled; an up-to-date library costs
  nothing, and a library older than the native sources beside it is never shipped.
- **No App Sandbox.** The app runs the model's code as real processes and confines each
  with TensorSharp's Seatbelt profile, which macOS will not apply inside the App Sandbox.
  The build is for distribution outside the Mac App Store.
  `Platforms/MacCatalyst/Entitlements.plist` supplies the runtime entitlements for
  Developer ID distribution while keeping App Sandbox off. Local Debug/Release
  builds use ad hoc signing unless you supply a signing identity; release packaging
  requires Developer ID signing and notarization as described above.
- **Debug and Release are two apps with one set of data.** `bin/Debug/.../TensorAgent.app`
  and `bin/Release/.../TensorAgent.app` share `~/Library/Application Support/TensorAgent`
  and `~/Library/Caches/TensorAgent`, but each offers only the catalog it was compiled
  with, so rebuild the one you open after pulling (`CONFIGURATION=Release build-mac.sh`
  for the Release one). A launch reclaims the models of entries the catalog has retired
  (`ModelCatalog.Retired`) and keeps a folder whose id it does not know, which a newer
  build may have installed; for the same reason it keeps, without loading it, a selected
  model it does not know.
- **The oldest Mac a source build runs on** is decided by the engine library, which `build-macos.sh`
  builds for the building Mac's own macOS unless `MACOSX_DEPLOYMENT_TARGET` says otherwise,
  not by the app's `SupportedOSPlatformVersion` (Mac Catalyst 17.0, macOS 14).
  The Desktop release workflow sets `MACOSX_DEPLOYMENT_TARGET=14.0` for its Apple
  Silicon packages; this build target does not establish runtime testing on every
  supported macOS version.
- **PATH.** An app started from the Finder or the Dock gets launchd's
  `/usr/bin:/bin:/usr/sbin:/sbin`, where Homebrew's `node`, `npm` and `python3.13` are not.
  At startup the app asks the login shell for its PATH and puts it first
  (`DesktopEnvironment`).
- **Runtime differs by release.** Stable v2026.12.07 and the Apple measurements
  below were built on .NET 10 / Mono; the historical LLVM and CoreCLR
  comparisons describe those builds. The .NET 11 source uses
  [CoreCLR by default on Apple MAUI targets](https://learn.microsoft.com/en-us/dotnet/maui/deployment/runtimes-compilation?view=net-maui-11.0).
  A Mac Catalyst debug build does not establish performance or validate a signed
  iPhone Release build and its **Ask TensorAgent** share extension. The iOS
  extension's earlier device workaround is not evidence of current Release behavior.

### On Windows

Build on a Windows machine with the `maui-windows` workload, and CUDA or Vulkan tooling
if the engine should have them (`TensorSharp.GGML.Native/build-windows.ps1` reads
`TENSORSHARP_GGML_NATIVE_ENABLE_CUDA` / `_VULKAN` as the desktop hosts do):

```
powershell -NoProfile -ExecutionPolicy Bypass -File TensorAgent\scripts\build-windows.ps1 -Configuration Release -Run
```

The script stops if the build fails, verifies that the bundled page and embedded
image editor match the current source, and then runs the app. Without `-Run`, it
prints the verified executable path:
`TensorAgent\src\TensorAgent.Maui\bin\Release\net11.0-windows10.0.19041.0\win-x64\TensorAgent.Maui.exe`.
Close a running instance before rebuilding. Building `TensorSharp.Server.Host`
updates the server, while TensorAgent needs its own build to update the embedded
UI in `TensorAgent.Core.dll` beside its executable.
For environments that use NuGet mirrors, `-PackageSource` accepts one or more
feed URLs for restore; the default uses the repository's NuGet configuration.

If restore reports `NU1301` with a TLS `HandshakeFailure` for `api.nuget.org`,
the installed workload is not the problem: NuGet cannot download packages such
as the Windows runtime packs. An optional configuration uses Microsoft's
`dotnet-public` feed and keeps vulnerability auditing enabled through NuGet's
separate `data.nuget.org` endpoint:

```powershell
Copy-Item eng/NuGet.dotnet-public.config NuGet.Config
dotnet build TensorSharp.slnx -c Release
```

Run these commands from the repository root. Keep this machine-specific
`NuGet.Config` local (add `/NuGet.Config` to `.git/info/exclude`); remove it to
return to your usual feeds. The mirror does not carry every third-party package
(including NLayer and NVorbis), so those packages need cached copies or another
reachable feed. Missing packages remain build errors. For a one-off override,
use `-p:RestoreConfigFile=<absolute-path-to-config>` on the solution build; its
separate TensorAgent build receives the same restore settings.

The app is unpackaged and carries the Windows App SDK runtime with it
(`WindowsPackageType=None`, `WindowsAppSDKSelfContained`). The model's code runs only
after **Run without a sandbox** is turned on: a job object bounds a process tree but
confines neither its files nor its network, so the switch is the same explicit choice as
the server's `--code-exec-unconfined`. The app does not dictate on Windows; Windows' own
voice typing (Windows+H) writes into the message box.

**Windows validation (2026-10-01).** Debug and Release built and ran on Windows x64
with .NET SDK 10.0.204, an i7-11800H, 32 GiB RAM and an RTX 3080 Laptop GPU (16 GiB).
The managed suite passed 895 tests, with 177 explicit skips; 21 MAUI project checks
and 12 focused native CPU/CUDA checks passed. The upstream ggml checkout was unchanged
at `353b63b439f27ab2cc19dac97ab1681ba6d2d084`.

The actual Debug app passed 12 WebView checks, a 1.55 MB upload, navigation away from
a streaming answer and back, and transcript recovery after a forced process restart.
The actual Release app passed 15 HTTP/SSE turns covering chat, saved conversations,
cancellation and recovery, PowerShell, Python-generated downloadable files, and a
synthetic vision question. With local **Gemma 4 12B QAT UD-Q4_K_XL** and its BF16
projector, CUDA, 8,192 context tokens and speculation disabled, three 128-token samples
gave **37.1–38.6 tok/s** (median **38.2**); warm first-token latency was **0.27–0.49 s**,
and the first chat took **3.78 s** to its first token. This quantization differs from
the built-in catalog entry. Peak process working set was **18.2 GB**, with **24.7 GB**
private bytes at the end: these measurements do not establish low-memory suitability.

To repeat with local weights, build the desired configuration, then run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File eng/validation/run-tensoragent-windows.ps1 -Configuration Release -Root C:/Works/TensorSharp/docs/validation/my-windows-run -Weights C:/models/model.gguf -Projector C:/models/mmproj.gguf -Tools
```

Use a fresh evidence directory and omit `-Projector` for text-only testing. `-Tools`
temporarily enables unconfined execution in this isolated test installation and restores
the setting afterwards. Debug additionally runs the WebView and navigation probes.
`TENSORAGENT_VALIDATION_ROOT`, `TENSORAGENT_VALIDATION_WEIGHTS` and
`TENSORAGENT_VALIDATION_MMPROJ` opt the app into isolated local
validation; ordinary launches use their normal data and catalog. Evidence is kept in
ignored `docs/validation/` or `artifacts/`.

This is bounded validation, not full coverage: manual visual review, physical camera
and native file dialogs, live catalog downloads, audio/video generation, other models
and GPU backends, and a long-duration soak were not verified. The picker exception
handler was compiled but its device/permission failure path was not exercised on hardware.

### Measured on a Mac

M5 Pro, 51.5 GB, macOS 27, Gemma 4 E2B Q8_0 on `ggml_metal`, the in-process
`SpeculationBench` (`TENSORAGENT_SPEC_BENCH=1`), second pass, medians. The CoreCLR column
is the same host code in `benchmarks/TensorAgentTtftBench --desktop --scenarios specbench`,
which is what the desktop server's runtime gives it; the Mac column is the Release app.

| Turn | CoreCLR first token | CoreCLR tok/s | Mac app first token | Mac app tok/s |
| --- | --- | --- | --- | --- |
| one word | 87 ms | | 150 ms | |
| prose, 160 tokens | 81 ms | 77.1 | 144 ms | 74.8 |
| quote the prompt, 219 tokens | 151 ms | 76.5 | 216 ms | 74.3 |
| quote its own answer | 81 ms | 76.3 | 144 ms | 74.2 |
| the same, speculative | 95 ms | 301.5 | 160 ms | 301.1 |

Decode is within 3% of CoreCLR and speculative decoding reaches the same rate. What Mono
costs is about 60 ms of managed work per turn before the first token. Without LLVM the Mac
app's steady-state decode was 72.5 tok/s and the first token 20-30% later.

**App Nap.** With the screen locked, five of eight runs of the Mac app had stretches of
47-58 tok/s where the same code on CoreCLR, in a terminal that macOS never naps, never
dropped below 73. The app now holds a user-initiated activity while a turn runs or the
engine has work (`DesktopActivity`); four runs of four afterwards held 74-75 tok/s, and
`pmset -g assertions` shows "TensorAgent is generating a reply" while it does.

`chat-e2e.py` against the Mac app with the same model: a question, a follow-up at 99.7%
cache reuse, a new chat from the shared-prefix checkpoint, a 398-token story, a thinking
turn, a shell command whose output only a real run can know, and the title on an image
all pass. An audio clip does not, on the phone, the Mac or the desktop server alike: with
the agent's tools declared (the shell, or the sub-agent tools alone), Gemma 4 E2B and E4B
answer that they cannot hear it, or reach for `whisper` and `ffmpeg` through the shell. The
clip does reach the model: the audio embeddings the chat injects are identical to the ones
`EngineParallelInferenceTests.Gemma4_AudioPrompt` transcribes, and the same request is
transcribed with no tools, with a single unrelated tool, or after 1,600 tokens of other
conversation. Telling the model in the message that the recording is attached did not
change the answer (0 of 3 for each wording tried), so this is recorded as a model
limitation rather than prompted around: turn off **Run code** and **Sub-agents** for a
turn that is about an audio clip.

The browser workflow also runs in the Mac app: with Qwen3.5 9B and the network switch on,
`eng/validation/validate-browser-skill.py --connection` (a file holding the app's
`tensoragent_token` cookie) had the Playwright skill drive a real headless Chrome through
a local form, submit the value it read off the page, and return a screenshot of the
result, in 66 s.

<a id="the-macs-own-models"></a>

### The desktop's larger models

These entries are offered by system RAM tier on Mac and Windows. The measurements
below are historical Mac app results; the separate IQ1_M Windows catalog-host
validation above does not validate that variant on Mac or compare its performance
to these runs.

Measured on the same M5 Pro (48 GB) on 2026-09-30, `ggml_metal`, the Debug app, with each
entry's files downloaded and verified by the app (Qwen3.8 27B's by `curl`, checked against
the same pins):

| | Qwen3.8 27B (UD-Q4_K_XL) | Muse-Glimmer 30B (UD-Q4_K_XL) |
| --- | --- | --- |
| `chat-e2e.py`: fact, follow-up, new chat, story, thinking, shell, image | 7 of 7 | 7 of 7 |
| plain decode in the app, ~7k-token prompts (the CLI's greedy benchmark at 6,800) | 14.0-14.1 tok/s (14.8) | 15.9-16.0 tok/s (17.2) |
| speculative decoding in the app | n-gram: prose 0.93x, quoting 1.76-1.90x | declined by the engine on Metal |
| prompt reuse, follow-up / new chat | 99.7% / 99.6% | 99.8% / 66% |
| app footprint at its highest, beside the weights | 8.8 GB beside 17.6 GB | 10.9 GB beside 15.9 GB |

On 2026-11-20 Muse-Glimmer moved to the shared decoder runtime (`MuseGlimmerRuntimeModel`). The same entry and files, the
entry's own settings (KV q8_0, speculation off), `chat-e2e.py`'s seven scenarios in the Mac app, the runtime against the
legacy model built from the commit before the switch, in one session:

| Muse-Glimmer 30B (UD-Q4_K_XL) | runtime | legacy |
| --- | --- | --- |
| `chat-e2e.py` | 7 of 7 | 7 of 7 |
| decode in the app (the 449-token story) | 17.0 tok/s | 17.1 tok/s |
| new chat: prompt reuse, time to the first token | 99.7%, 0.83 s | 62.3% (the legacy ring's 4,352-token cap), 8.20 s |
| image turn: time to the first token | 6.8 s | 35.1 s |
| app footprint after loading / at its highest, beside the weights | 12.2 / 13.4 GB | 11.5 / 12.7 GB |
| system wired at its highest (memguard) | 22.5 GB | 26.6 GB |

With speculation on (the drafter loaded) the runtime's tool turns decoded at 34-40 tok/s and the story at 15.6 tok/s (the
cost governor parks the drafter on prose).

On 2026-12-21 Muse-Glimmer 1.5 30B joined the catalog as its own entry; the 1.0 entry and its files stay. On the same M5
Pro, with the projector and the drafter installed and a new desktop's settings (KV q8_0, speculation on):

| Muse-Glimmer 1.5 30B (INT4 as Q4_K) | packed for int8 products (M5) | ggml's Q4_K products (`TS_GROUPED_INT4=0`, the route of Macs before M5) |
| --- | --- | --- |
| `chat-e2e.py`, Debug app | 7 of 7 | 7 of 7 |
| new chat: prompt reuse, time to the first token | 99.7%, 0.6 s | 99.7%, 0.8 s |
| image turn: time to the first token | 5.6-5.9 s | 7.0 s |
| app footprint at its highest, beside the mapped weights it still reads | 21 GB beside none | 6.0 GB beside 15.7 GB |

Two questions about an attached MP4 were answered correctly too. The Release app's own benchmark
(`TENSORAGENT_SPEC_BENCH=1`, 7k-token prompts, one pass) decoded plain at 17.7-17.9 tok/s; with the drafter prose ran at
19.9 tok/s and text quoted from the prompt at 127-148 tok/s. A Debug build samples in unoptimized code, which cost this model
about 26 ms a token, so judge speed in a Release build. The older-Mac column is the same M5 with the packed products turned
off, not a run on an older Mac. An iPhone, an iPad and Windows were not tried.

On 2026-11-05 the Qwen3.8 27B entry moved to the files of
[`qwen3.8-27b-metal-dflash2.json`](../config/qwen3.8-27b-metal-dflash2.json): UD-IQ3_XXS
(10.9 GB), the BF16 projector and the DFlash2 Q4_K_M drafter. The app runs that drafter with
7 drafts per step and no confidence gate, the config's measured settings (the entry's
`DraftTuning`, applied only while that drafter speculates on `ggml_metal`; on `ggml_cuda` the engine's own
windows measured faster). In the Debug Mac app on the same
M5 Pro it passed the same seven `chat-e2e.py` scenarios, and every turn after the first
reused 98.3-99.7% of its prompt. The first turn reused nothing because the warm-up ran with
thinking on and the question had it off. The footprint peaked at 9.9 GB
(`phys_footprint_peak`) beside 12.1 GB of weights and drafter, so the entry stays at 32 GB.
The column above is the UD-Q4_K_XL entry it replaced.

The 5-7% plain-decode gap to the CLI was not broken down further; the two differ in
more than the runtime (the app samples with the card's temperature, top-k and top-p and
streams through the chat pipeline, where the CLI benchmark takes the argmax). Three
things were changed for these two models:

- **The phone's cache budget** (`LeanCaches` on both entries). With the engine's desktop
  defaults the app grew to 18.8 GB beside Qwen3.8 27B's weights over those seven turns,
  and the machine fell to 0.1 GB free with 10.6 GB compressed; the phone's budget held it
  at 8.8 GB with the same reuse. The tiers are the weights, that footprint and about 5 GB
  for macOS, so 32 GB rather than 24.
- **Only a catalog draft head speculates.** Qwen3.8 27B's GGUF carries its own NextN/MTP
  layer, which the engine attaches; with it the app decoded slower in every turn shape
  (prose 0.83x, quoting 0.89-0.93x), because a four-token verify of the dense trunk costs
  about twice a plain token on Metal. n-gram takes its place (the table).
- **Muse-Glimmer reasons before it answers, even with thinking off**, and sometimes long:
  asked for a 250-word story it wrote the story to a file and counted its words with
  `wc -w` before answering. Its q8_0 cache stayed clean through a 1,542-word answer that
  grew the full-attention layers past 8,192 rows mid-reply. A new chat reuses only the
  first 4,352 tokens of the shared prompt, the size of its sliding-window ring (a longer
  saved prefix cannot be restored into the ring), so its first token takes about 7 s.
  Its vision tower takes 16 s on a 1260x840 image in the CLI and 24 s in the app.

Qwen-Image 2.1, the same day: a 1024x1024 picture at 40 steps took 324.5 s in the app
against 318.7 s for the CLI on the same files (7.84 and 7.83 s a step; the rest is the
eight previews the page shows), and the two pictures are pixel-identical. An edit of a
1253x836 photo at 1248x832 took 412 s against 399 s. Two engine fixes made that so; before
them the edit took 495 s in the app:

- **The VAE encoder runs fused on Metal.** Its average-down step front-pads time, which
  upstream ggml-metal cannot do, and that one node had refused the whole encoder graph, so
  every Metal edit encoded its photo per convolution. The leading zeros are now a concat
  where the pad is refused: 3.6 to 1.9 s in the CLI and 18 to 1.6 s in the app, with the
  edited picture 63 dB from the old one.
- **Weights are not transposed on the host.** The vision encoder's linear layers built a
  transposed copy of every weight on first use through a one-float-at-a-time loop (and
  the native multiply packed it back on every call). They now pass the weight as a
  transposed view, bit-identical, and that copy is tiled for the encoders that still make
  one: the reference photo's encode went from 7.3 to 3.7 s in the CLI and from 77 to 13 s
  in the app, and Gemma 4 E2B's first audio turn from 57 to 9 s.

MiniMax-H3, on 2026-09-30 and 2026-10-01 (ggml `353b63b4`, unmodified): the Debug app
(Mono) against the CLI (CoreCLR), 22 frames at 20 steps.

| | App | CLI |
| --- | --- | --- |
| from words, 640x384 | 150.0-152.9 s over three clips (6.84-6.86 s a step) | 147.7 s (~6.5 s a step) |
| from a photo, 608x416 | 216.5-223 s (9.5 s a step) | 209.3 s |
| around one reference photo, 640x384 | 199-210 s (9.2 s a step) | not run |

The app's footprint peaked at 2.24 GB on a photo turn (1.05 GB from words alone), and the
machine's wired memory at about 20 GB: the denoiser and the video VAE during the decode,
on top of the ~3.5 GB the system wires anyway. The largest file a stage maps is the
18.22 GB text encoder, so the tier is 18.22 + 2.24 + 5 GB for macOS = 25.5 GB: 32 GB
rather than 24 (`CatalogTests.EachDesktopEntryFitsItsTierBesideMacOS`). That fits only
because the engine now hands the denoiser and both VAEs back before the next clip's text
encoder runs; it used to keep all three device-resident between clips. Measured on a
quiet machine, two identical clips from words per arm: peak wired memory 19.1 GB by
default against 33.3 GB with `TS_H3_KEEP_RESIDENT=1` (the old behaviour, a switch since
removed, reached in the
second clip's text phase), for 1.3 s more text conditioning on the second clip (2.8 s
against 1.5 s). The clips took 151.4 and 148.9 s against 148.4 and 147.4 s, about 1%
apart and inside the 3 s by which the identical first clips differed between the arms.
The soundtrack is byte-identical to the CLI's for the same seed; the H.264 frames are
39.3 dB PSNR at the worst and 39.9 dB on average from the CLI's lossless PNG frames, and
the AAC track correlates 0.9986 / 0.9988 (left / right) with the WAV. A `WKWebView`
plays the clip from the app's loopback server: readyState 4, the full duration, one video
and one audio track (`eng/validation/webview-media-check.swift`).

Fixed along the way, besides the hard links in "Downloads" below:

- **Quitting no longer aborts.** Every quit after any GPU work aborted on
  `GGML_ASSERT([rsets->data count] == 0)` in ggml-metal's static destructor: Mono raises
  ProcessExit only for a managed shutdown, and AppKit's quit ends in `exit()`. The Mac
  app's `WillTerminate` now stops the turns, waits, releases the model and frees the
  engine. Catalyst gives that callback about 5 s before its watchdog calls `exit()`, and
  one step of a clip is about 7 s, so a quit mid-clip waits 3 s and then leaves with
  `_exit`, without destructors, rather than release the model under the GPU. Switching
  models during a picture or a clip now waits for it too, for up to 5 minutes. (Since
  January 2027 all of the shutdown runs on a thread of its own and has 4.5 s. Before,
  closing Video Studio waited for the main thread, which was waiting for it: every quit
  took five seconds and left a crash report. A call is ended first, nothing is read ahead
  any more, and tool servers are asked to leave while the model finishes its step. What the
  agent runs, in a turn or in the background, ends with the app.)
- **The soundtrack is inside the MP4,** as AAC (two channels, 32 kHz, 128 kbit/s), index
  first, with the 32 kHz WAV still written beside it. A first version handed AVFoundation
  a managed array that the encoder read after its wrapper was disposed, and the track
  carried a ~5 kHz whine at a fifth of the level, different on every run; the memory is
  now CoreMedia's. The media probe's `mp4-soundtrack` check decodes a tone back.
- **A transparent PNG reaches the model as stored.** Core Graphics decoded it
  premultiplied, which keeps none of a pixel's colour where alpha is 0, and a mostly
  transparent picture reached MiniMax-H3 as black blotches (27% near-black pixels in the
  first frame, against 0.1% from the CLI). Such a PNG, if it embeds no colour profile, is
  now read by the managed PNG codec; media-probe check `png-transparent-colour`.
- **Companions follow every load**, keyed by family, not just the one at startup:
  switching between Qwen-Image and MiniMax-H3 left the other's paths, and MiniMax-H3's
  fallback scan of the model store would have taken Qwen-Image's 8B text encoder for its
  own. A diffusion entry loads only when it is completely downloaded, a video entry is
  never tried on the CPU backend (a clip that takes minutes on the GPU would take hours),
  and the prefix-cache warm-up skips video models.
- **Files answer Range and HEAD.** The loopback server answered every request with 200
  and the whole file, and Apple's Safari Web Content Guide requires a server that hosts
  media for iOS to support byte-range requests. It now answers 206 or 416 with
  Accept-Ranges, and HEAD as RFC 9110 says (a ranged HEAD as an unranged GET, as ASP.NET
  does). WebKit on macOS played the short clip without ranges as well, so what this buys
  (seeking, and iOS's media loader) has not been observed in a run.

Qwen3.8 Flash Next (UD-Q2_K_XL), on 2026-10-01 (ggml `353b63b`, unmodified): the Debug app, the three
shards downloaded, linked into its store and verified, 78.9 GB of weights on a Mac with
51.5 GB of RAM. The engine planned the placement at load: the first 33 layers' routed
experts (31.7 GB) run on the host straight from the file mapping, the GPU holds the other
15 layers' (14.4 GB), and of the 28.8 GB n-gram table only the 16 rows a token needs are
ever read (see the [model card](../docs/models/qwen38-flash-next.md#larger-than-memory)).

| | Qwen3.8 Flash Next (UD-Q2_K_XL) |
| --- | --- |
| `chat-e2e.py`: fact, follow-up, new chat, story, thinking, shell | 5 of 6 (thinking: see below) |
| plain decode in the app, a 7.2k-token prompt (the CLI, greedy, a 1.8k-token prompt) | 9.9 tok/s (12.8-12.9) |
| prompt reuse, follow-up / new chat / story / shell | 99.7% / 99.65% / 99.5% / 98.7% |
| first token, follow-up / new chat / shell | 3.1 s / 3.0 s / 6.9 s |
| warm-up after a load (the 7.2k-token shared prompt) | 85.2 s |
| app footprint at its highest, beside the weights | 7.31 GB beside 18.3 GB resident |

- **The thinking scenario failed on the model's own choice.** Asked with thinking on whether
  91 is prime, it answered "No. 91 = 7 × 13" and wrote no reasoning first. Given harder
  questions it reasoned in 3 of 3 tries.
- **The other thinking mode starts cold.** The warm-up follows the "Show reasoning by
  default" setting, and this template puts its thinking instructions near the top of the
  system turn, so the two modes share no prefix: the first message in the other mode read
  its whole 7,243-token prompt, 108 s. That mode is cached from then on.
- **It depends on the page cache.** In the CLI the same 1.8k-token run decoded at
  12.8-12.9 tok/s, and at 10.3-11.3 tok/s with the machine at 174 MB free and 5 GB
  compressed: experts the page cache has dropped come back from the SSD.
- **The tier.** 18.34 GB of resident weights, the 7.31 GB footprint and 5 GB for macOS make
  30.7 GB, and the 17.3 GB left must cache at least a third of the 31.7 GB of experts read
  from the SSD (`CatalogTests.EachDesktopEntryFitsItsTierBesideMacOS`). At 32 GB the
  30.7 GB would leave too little for that cache, so the Q2 catalog entry retains its
  48 GB minimum system RAM tier.

On 2026-12-04 Qwen4 35B-A3B (UD-Q4_K_XL, the files of [`qwen4-35b-a3b.json`](../config/qwen4-35b-a3b.json)) joined
the 48 GB tier, measured the same way on the same M5 Pro with the app's default q4_0 cache and `LeanCaches`:

| Qwen4 35B-A3B (UD-Q4_K_XL) | |
| --- | --- |
| `chat-e2e.py`: fact, follow-up, new chat, story, thinking, shell, image | 7 of 7 |
| load | 4.2 s; only the 23.0 GiB trunk is prefaulted, the 11.5 GB n-gram table is read from the SSD on demand |
| plain decode in the app, ~7k-token prompts (the server's greedy benchmark at 4K) | 44.1-45.1 tok/s (51-52) |
| speculative decoding in the app | n-gram: prose 0.97x, quoting the prompt 1.07x, quoting its own answer 1.42x |
| prompt reuse, follow-up / new chat | 99.7% / 99.7% |
| app footprint at its highest, beside the weights | 5.5 GB beside the 24.7 GB trunk |

24.7 + 5.5 GB and about 5 GB for macOS is about 35 GB, so the entry needs 48 GB rather than 32.

Those numbers predate the entry's DFlash2 drafter and the F16 cache it now keeps. With the drafter installed the app
speculates with it instead of n-gram, and the engine chooses how many tokens to draft at every step. Both follow a
measurement of 2026-12-26 on the same M5 Pro (the server with the app's settings; three greedy texts of each kind, up to 384
tokens, two rounds, the median in tok/s):

| Cache and draft limit | code | prose | Chinese | rewriting a given text |
| --- | --- | --- | --- | --- |
| F16, the engine's own limit (the app now) | 152 | 95 | 84 | 349 |
| Q8, the engine's own limit | 136 | 90 | 81 | 326 |
| Q8, at most 4 drafts and a fixed gate (the desktop app before) | 132 | 93 | 86 | 179 |

An 8-bit cache would save 0.3 GB in a full 32K window.

On 2026-12-29 Mistral 5 Nano 95B-A7B (UD-IQ2_XXS, the files of [`mistral-5-nano.json`](../config/mistral-5-nano.json)) joined the
48 GB tier, measured on the same M5 Pro with the projector and the DFlash2 drafter, through the app's host
(`eng/validation/TensorAgentHost`), not in the app itself:

| Mistral 5 Nano 95B-A7B (UD-IQ2_XXS) | |
| --- | --- |
| `chat-e2e.py`: fact, follow-up, new chat, story, thinking, shell, image | 7 of 7, twice |
| load | 21.7 s the first time, 14.5 s of it to measure what a draft costs (kept on disk); 0.6 s after that |
| first token of the first message: 6.4k-token prompt read / found on disk | 4.9 s / 0.6 s |
| first token, follow-up / new chat / story / shell | 0.11-0.18 s |
| first token of a question about a picture | 2.0 s |
| decode, short answers / a 2,100-token story | 54-84 / 106-113 tok/s |
| prompt reuse, follow-up / new chat | 99.8% / 99.8% |
| footprint at its highest, beside the files | 2.9 GB beside 31.3 GB |

31.3 + 2.9 GB and about 5 GB for macOS is about 39 GB, so the entry needs 48 GB rather than 32.

## Layout

```
TensorAgent/
  scripts/          build, run and verify; prepare-python.sh; verify-skills.py
  skills/           17 source packs (15 bundled on iOS), plus static runtime verdicts and provenance
  python-runtime/   staged CPython (not in git; produced by prepare-python.sh)
  src/TensorAgent.Core/
    Catalog/        the model list, the store, install state, license terms and their acceptances
                    (Licenses/: the license texts the app shows verbatim)
    Downloads/      resumable, verified downloads, and the manager that owns them
    Sessions/       conversations, and the recorder that keeps them in step with the page
    Settings/       the two sandbox switches and the rest
    Hosting/        the loopback server, the route table, and AgentAppHost
    Interop/        the one DllImport resolver CPython and JavaScriptCore share, and hard links
    Shell/          the in-process POSIX shell and the agent host's backends (in-process, desktop)
    Sandbox/        ExecutionPolicy and ConfinedPaths, shared by all three runtimes
    Python/         embedded CPython and the wheel installer
    JavaScript/     JavaScriptCore over its C API, with Node-shaped globals
    WebUi/          the script appended to the app's own page, and its strings runtime (i18n.js)
    Localization/   the interface's string tables, one folder per language, and Loc
    Sharing/        durable-inbox import, bounded composer handoff, ACK lifecycle
  src/TensorAgent.Sharing/
                    dependency-free envelope format and prompt composition contract;
                    the languages, the string engine and the share extension's tables
  src/TensorAgent.ShareExtension/
                    iOS share sheet, NSItemProvider readers, Safari preprocessing
  src/TensorAgent.Maui/
    MainPage        the WebView, the attachment row, dictation
    Pages/          models (and the license terms asked before a download), chats, settings, about
    Hosting/        where the files live on this device; the engine and media probes
    Services/Apple/ device memory, Quick Look and dictation, for iOS and the Mac app
    Platforms/iOS/  app and scene lifecycle, background downloads and generation,
                    loopback probe, share inbox
    Platforms/MacCatalyst/
                    the Mac app's delegates and Info.plist (no App Sandbox; see below)
    Platforms/Windows/
                    the WinUI entry point, and Windows' device memory, file opening
                    and (absent) dictation
  tests/TensorAgent.Tests/
```

`AgentAppHost` is deliberately in the platform-neutral project. An iOS app cannot
be unit-tested from a terminal, so the wiring is only ever checked if it can be
started, driven over real HTTP and torn down on a development machine.

## How it differs from the desktop, and why

**No ASP.NET Core.** There is no iOS runtime pack for it, so the transport is
`System.Net.HttpListener` and the routes are bound by hand. The payloads and the
event-stream framing are byte-compatible with the Server's.

**One interpreter, started once, and everyone waits for it.** CPython is a
process-wide singleton here, and `EmbeddedPython` starts it on first use. Publishing
"already tried" before the work rather than after it made the fast path a window into a
half-started interpreter — and the app opens that window on every launch, because the
page fetches `/api/agent/engine` as it loads (which asks for the version, which starts
CPython) while the self-test runs `python3` on another thread. The visible cost was a
model being told "no Python interpreter is embedded in this build" by a build that has
one, on the first command of a session, after which it stops reaching for the shell.

**No child processes.** `Process.Start` is unsupported on iOS, so the agent host's
`IShellBackend` seam is filled by an in-process interpreter. Confinement moves from
the kernel to the runtimes: every path goes through `ConfinedPaths`, every network
call consults the policy first. The backend reports that honestly, including the
one thing it genuinely cannot do — preempt a builtin already inside a long call.

**Native execution when hosted on desktop.** `AgentPaths.ExecutionMode` defaults to
`Auto`: an `AgentAppHost` running on macOS, Linux or Windows uses `DesktopShellBackend`
over TensorSharp's shared `ProcessShellBackend`, OS sandbox, shell sessions and package
installer. Real Node.js, npm/npx, Python and other programs on the host can then run
inside the session workspace. On macOS and Linux the process backend requires an
available sandbox; Windows requires the explicit **Run without a sandbox** setting.
It never silently falls back to unrestricted execution. Set `AgentExecutionMode.InProcess` when a desktop test is intended to emulate
the iOS runtimes. Embedded runtime injection is not supported in process mode.

The Playwright skill (`skills/playwright`, which drives a browser with `playwright-cli`
from `@playwright/cli`, run through `npx`) requires actual Node.js/npm and browser child
processes. These capabilities are available on the desktop execution path when their
dependencies are present, but cannot be supplied to the iOS app by widening its sandbox.
The full model-driven browser workflow is recorded on macOS arm64. Windows supports
the native JavaScript skill runner with explicit unconfined execution; the scripted
`WindowsBrowserSkillProbe` checks a local synthetic login form, window state, session
reuse and cleanup. Those checks do not establish a model-driven workflow or physical
user visibility. On Linux each command runs in its own PID namespace, so a detached
`playwright-cli` session cannot be assumed to survive between calls. See the
[Windows setup and validation scope](../docs/playwright_agent.md#windows-desktop).
The skill is left out of the iOS app bundle (see "Skills" below), because the app can
start neither a Node package manager nor a browser; it stays in `TensorAgent/skills` for
the desktop hosts. Its requirements
and desktop setup are in
[Running browser and native-runtime skills](../docs/playwright_agent.md#tensoragent).
No browser-specific bridge is used. A nonempty `networkHosts` restriction is enforced by
the embedded backend; the desktop backend refuses network-enabled launches under that
restriction because its general process sandbox cannot enforce DNS host allow-lists.

For HTTP/WebUI validation of the desktop host, use the reusable launcher:

```sh
dotnet run --project eng/validation/TensorAgentHost -- \
  --root artifacts/tensoragent-browser --skills TensorAgent/skills \
  --weights /path/to/model.gguf --network --port 5038
```

`--backend` defaults to `ggml_metal` on macOS and `ggml_cpu` elsewhere, `--context` to
32768 and `--max-tokens` to 4096, `--port 0` picks a free port, and `--web-root` serves
another copy of the phone page (by default the checkout's
`TensorAgent/src/TensorAgent.Maui/wwwroot`). The launcher turns speculative decoding off.
It writes its loopback URL and authentication cookie to
`artifacts/tensoragent-browser/connection.json`. The browser-workflow validator
(`eng/validation/validate-browser-skill.py`) accepts that file via `--connection`.
Desktop results do not establish browser support on iOS.

**Qwen4 Safetensors on Linux Blackwell.** The desktop host launcher can run
TensorAgent Core and its loopback Web UI against a local ModelOpt NVFP4 snapshot.
Use the same [Blackwell preset](../config/local/qwen4-35b-a3b-blackwell-nvfp4.json) as
the server. The launcher imports its model path, backend, cache dtype, generation
cap and environment defaults. Launcher flags can override those options and a
supplied `--settings` file preserves its app settings, including per-request
sampling. Run from the repository root with a CUDA-enabled build and local weights.

```sh
TENSORSHARP_QWEN4_SNAPSHOT=/path/to/qwen4-nvfp4 \
  dotnet run --project eng/validation/TensorAgentHost -c Release -- \
    --root artifacts/tensoragent-qwen4 --skills TensorAgent/skills \
    --config config/local/qwen4-35b-a3b-blackwell-nvfp4.json
````

Open the `entryUrl` printed by the launcher. The snapshot directory resolves to
its `model.safetensors.index.json`. The first model load may create a local weight
cache. See the [Qwen4 download and cache instructions](../docs/models/qwen4.md#hugging-face-safetensors).
For a single stream with prompts up to 256K, append a second `--config` pointing
to the [long-context settings](../config/local/qwen4-35b-a3b-blackwell-long-context.json).
The macOS and Windows MAUI apps continue to offer Qwen4 through the catalog's
pinned GGUF entry.

**The transcript is the host's, and it carries the attachments.** The Web UI keeps
its history in the page and nowhere else; on a phone the app is suspended and killed
constantly, so it is written on this side instead. What that costs is that the page
has to send everything worth keeping, and for a while it did not: a message's file
paths went to the model and nothing about them went to the transcript, so a chat with
a photo in it reopened as the words with a blank where the picture had been. The page
now sends an `attachments` array — the stored name, the name the user knows it by,
what kind of thing it is — and every URL in a saved chat is derived from that stored
name rather than remembered, so a transcript cannot point at an address that has
moved. The same array is what the host stages into the working directory of anything
the model runs, which is how "make a PDF of this photo" became a thing that works:
before it, only TEXT uploads were staged, so the model could see the picture and had
no file to open.

**Weights are not backed up.** Models go under `Library/Caches`, excluded from
iCloud; conversations, settings and installed skills go under
`Library/Application Support`, which is backed up. A five-gigabyte byte-identical
copy of a public file has no business in a user's iCloud quota. The app's own folder
in Files and Finder (its `Documents` directory) stays empty, because nothing is read
from or written to it: a model for a sideload-only catalog entry (the catalog supports
them, though no built-in entry is one) comes in through the Files picker on the
Models page, which copies it into the store, and a generated file goes out through
QuickLook or the share sheet.

**Downloads outlive the screen that started them.** `ModelDownloadManager` owns every
transfer for the life of the app: the model list attaches to a running job when it
opens and detaches when it closes, `POST /api/agent/catalog/{id}/download` is a window
on the job rather than its owner, and only `…/download/cancel` stops one. Leaving for
the chat, opening any other page, or dropping the progress stream now costs nothing.

Leaving the APP is the part iOS decides. A background-task assertion is held while
bytes are moving, which buys a while rather than an exemption — long enough to glance
at a message, not long enough for five gigabytes. What makes that survivable is that
nothing is ever lost: every file is written through its `.part`, so a transfer the
system does eventually stop resumes from the byte it reached, and the app restarts it
by itself when it comes back to the foreground. The user never taps twice. The one thing
that starts over is a partial file of another upload: when a new build of the app names a
newer revision of a file, the bytes kept of the older one are of no use to it.

A file that another installed entry already holds byte for byte (the same pinned size and
SHA-256) is hard-linked from there rather than downloaded, before the first transfer
starts, and the Models page counts only what will be fetched. The MiniMax-H3 entry
downloads both denoisers and six shared companion files once; its alternate denoiser
stays available for mode switching without a second model entry.

**A license that must be accepted is asked for before the download, every time it changes.**
An entry whose license limits where and by whom it may be used declares its terms in the
catalog (`CatalogModel.LicenseTerms`; today only the two MiniMax-H3-Image entries). Before its
first download the Models page shows them -- a summary in the interface language, the license
text verbatim (shipped with the app, so it is readable before anything is fetched) and a link to
it -- and starts the download only on **Accept and download**; **Decline** or closing the page
starts nothing. The answer is kept in `license-acceptances.json` in the app's data folder, per
entry and per license revision (the SHA-256 of that text), so another entry, or a catalog that
ships a new text, asks again. The gate is in the store and the download manager, not the page:
a resume, the debug download hook and `POST /api/agent/catalog/{id}/download` (which answers
`409` with the terms; the answer goes to `POST /api/agent/catalog/{id}/license`) are refused the
same way. Entries without terms are unaffected. A LoRA plug-in under its base model's license
(`CatalogLora.LicenseTerms`; today the MiniMax-H3-Image pDMD plug-in) downloads only once that
license is accepted: an acceptance of the same revision for an entry it applies to covers it, and
without one its download (the store, the host, `POST /api/agent/loras/{id}/download`, which
answers `409` with the base entry's terms) is refused before anything is fetched. See
[the MiniMax-H3-Image guide](../docs/models/minimax-h3-image.md#tensoragent).

An entry published as several shards of one model (Qwen3.8 Flash Next's three gguf-split
files) counts as installed only when every shard is complete. The app refuses to load one
with a shard missing or short ("Qwen3.8 Flash Next is not completely downloaded yet.")
rather than hand the engine a first shard whose neighbours are not there, and a launch
does not restore such an entry as the selected model.

**Leaving the APP mid-answer no longer costs the answer.** Leaving the chat is
`ChatTurnManager`'s problem; leaving TensorAgent altogether is a different problem with a
harder rule behind it. iOS does not let an app that is not frontmost submit work to the
GPU — there is no entitlement for it and no background mode that grants it on an iPhone
— and ggml-metal's reaction to a refused command buffer is not to retry but to latch:
`ggml_metal_synchronize` reports `command buffer 0 failed with status 5 | error:
Insufficient Permission (to submit GPU work from background)`, sets a sticky `has_error`,
and every `graph_compute` after it returns `GGML_STATUS_FAILED` "until the backend is
recreated". One badly-timed submission therefore did not cost a token. It cost the model
for the rest of the process, so the answer died AND every message after it, until the app
was force-quit. Holding a background-task assertion made it worse rather than better: it
guaranteed thirty seconds of submissions the GPU was never going to accept.

Three things now stand between the user and that. A `ComputeGate`
(`TensorSharp.Runtime.Scheduling`) is closed on `willResignActive` — several hundred
milliseconds before `didEnterBackground`, which is the difference between stopping in
time and not — and opened on `didBecomeActive`. The **engine's own step loop** parks on
it between two steps (`InferenceEngine.ComputeGate`), which is what actually stops the
GPU: the engine decodes on its own thread into an unbounded channel, so a page or a
wrapper that merely stops reading stops nothing. The host's stream wrapper waits on the
same gate before every pull, so no new request — and no cache warm-up — is submitted
from the background either. The turn does not fail, it pauses, and carries on from the
same token when the user comes back. A locked screen is the same event and takes the
same path.

The gate cannot be perfect, because a step already in flight when the user swipes away
is already doomed — iOS offers no barrier to wait behind, and a prefill step can take
seconds. So the second thing is that the fault is recognised when it happens, and the
third is that it is repaired.

Recognition had to be taught the shape the fault actually arrives in. The chat service
catches the failure and ends the stream with a `done` frame carrying the message, so a
wrapper watching only for exceptions watches the wrong thing — which is exactly what the
first device run showed: the turn dead, the engine still marked healthy, and every
message afterwards dying too. A frame whose error names a refused command buffer, the
background-execution refusal, or the backend needing to be recreated now marks the
engine (`AgentAppHost.ReadsLikeAPoisonedEngine`).

The repair took a device to get right, twice. Reloading the weights does nothing: the
ggml backend is a process global that a model load never touches, so the "repaired"
engine was the same poisoned Metal context with fresh weights in it and the answer failed
again with the identical sentence. The native layer said as much in a comment — a
`std::once_flag` made the backend a one-shot and the honest advice was to restart the
host, which on a phone means the app. `TSGgml_RecreateBackend` is the missing half: it
tears the backend down the way shutdown does, un-shoots that one-shot, clears the latched
failure, and builds a new one. The model is released FIRST, because its tensors live in
the buffers being freed (`ModelService.UnloadModelAndRecreateBackend`). And the rebuild
itself waits for the gate, which is the second thing the device taught: loading a model
is GPU work too, so a repair attempted at the moment of backgrounding produces a backend
that is poisoned before its first token.

The one place a dead backend is met with nothing running is the warm-up itself — a GPU
reset caused by the previous process being killed mid-compute lands there — and the
warm-up then rebuilds the backend and warms the new one immediately
(`RebuildAfterAPoisonedWarmUp`: now, then after 15 s, then after 60 s, because the reset
that causes the fault discards every command buffer for the next minute or so — three
fresh backends faulted in 53 s, observed — and never more than three times per launch),
because leaving it to the
next message cost that message the rebuild AND the whole prompt: a 40 s first token on
a new chat, measured, where the user had done nothing wrong.

What the user sees is a sentence saying the GPU was interrupted, and then their answer
carrying on. The half-written text is handed back to the model as its own words with an
instruction to continue from exactly where it stopped — the KV cache went with the
backend so the prompt is re-read either way, but the READER loses nothing. Those two
extra messages are marked so they stay out of the transcript. A fragment too short to be
worth continuing, or one that stops inside a tool call, is started cleanly instead, and
says so.

Warnings and errors are also written to `Library/Caches/TensorAgent/logs/errors.log`,
with their stacks, and every lifecycle event and gate wait to `logs/background.log`:
`devicectl --console` detaches the moment the app is backgrounded, which is when the
failures worth reading about happen, and the files come back with `devicectl device
copy from`.

**Coming back after minutes away no longer needs a force-quit.** The gate above keeps
the *model* alive across an absence; the thing that died instead was the page's way of
reaching it. iOS reclaims — "defuncts" — the sockets of a suspended app, the listening
socket included and 127.0.0.1 no exception, and the app is suspended about thirty
seconds after it leaves the screen. The managed `HttpListener` the loopback server is
built on hides that completely: the pending accept stays parked, `IsListening` stays
true, nothing is thrown and nothing is logged, while every connection the WebView
opens is refused. The page saw that as WebKit's one-size-fits-all `TypeError: Load
failed` on every request; the only request whose failure it displayed was the share
claim it makes on becoming visible — hence "Could not open the shared item: Load
failed" — and the lookups that would have re-attached the answer failed silently
around it. The host, meanwhile, was fine: the trace shows the turn resuming after a
27-minute absence in the same second the user saw the error, and the process being
force-quit thirty seconds later.

Two layers fix it, because two things were wrong. The host now PROBES its listener on
every return to the foreground (`LoopbackLifecycle` on `willEnterForeground` →
`AgentAppHost.OnForegroundAsync` → `LoopbackServer.EnsureListeningAsync`: a real TCP
connect and a `GET /health`, the one thing a defunct socket cannot fake) and rebuilds
it when the probe fails — `Stop()` + `Start()` on the same instance keeps the same
port, so the page's origin, its token cookie and its composer are untouched; only if
the port cannot be had again does the server move, and then the WebView is
navigated to the new entry URL and comes back to the same chat and the same running
turn. The result is one line in `background.log` either way (`foreground: loopback
listener alive (...)` or `... DEAD; ...; rebound on port N`), and the page is nudged
again once the transport is known good.

The page, for its part, had four habits that turned any lost stream into a chat that
never recovered, and a lost stream needs no reclaimed socket — a suspended content
process, a replaced WebKit networking process, or a keep-alive connection the host
closed after 15 s idle will all do it. It trusted a stream *object* as proof of a
stream (`resumeTurn` returned early while one existed, so a dead one was never
replaced); it retried a failed lookup exactly once, 800 ms later, and then stopped
forever; it took a stream that ended without the host's `done` frame for a finished
answer, pushed the fragment into the history, and then, when it re-attached, rendered
the whole answer under it in a second bubble and saved both; and a POST that failed
at the transport — which CFNetwork never replays, unlike a GET — surfaced as an error.
Now a stream is trusted only while it is *delivering* (the host writes a keep-alive
every 5 s, so eight seconds of silence means it is dead and it is superseded — checked
on becoming visible, on the app's nudge, and by a watchdog, because a connection that
dies without a FIN raises no event at all), a failed lookup is retried with backoff for
about forty seconds before the page gives the screen back and says so, an early end
re-reads the turn — running or just finished — rather than mistaking a fragment for the
answer, a send that lost its stream during the prefill attaches to the turn the host
started (or puts the words back in the composer if it never did), and every `post()` is
retried once on a transport failure. Three things it will not do: supersede a request
that has not been answered yet (its headers carry the turn id, and the host consumes a
shared draft when it accepts it — aborting one made every later send a 409); take a
turn it has already read for the answer to a new question (a finished turn is retained
for an hour, so "what is this conversation generating" is very often the *previous*
question's); or leave a recovery armed after Stop or a chat switch. A reader that was
superseded, or stopped, is ignored when its failure finally arrives; the replayed
answer is painted once per chunk rather than once per frame, and a turn's errors and
restart notices are said once however often it is replayed. What the page
saw is kept in a small ring buffer (`window.TensorAgent.diagnostics()`) that the app
writes into `background.log` on every return, because nothing else ever records what
happened on that side. The whole transition is driven by
`scripts/verify-background.sh` with `CHECK=page`; the page's state machine is pinned
by `WebUiPageTests` against a fake transport that can refuse, hang, drop and abort.

**Metal.** On a device `ggml_metal` is the default and the first backend offered.
The simulator slice has no Metal at all — the simulator GPU is Apple1/Apple2 and
has no `simdgroup_matrix` — so there it is not offered, and CPU is the default.
The page is never shown a backend the build cannot initialise: a default that does
not exist puts the user one tap from a load that fails.

## Skills

`scripts/verify-skills.py` checks static phone-runtime compatibility by parsing every
Python script and resolving each import against the staged interpreter, and by checking
every `.sh` / `.bash` script for the Node package managers and bundlers (npm, npx, pnpm,
yarn, parcel, vite) the in-app shell does not have. It refuses anything reaching for a
capability iOS does not have. The current shared source has **17 skills**;
`skills/verdicts.json` admits **15** for the in-process runtime and excludes two:
`playwright`, whose only script execs `npx` to drive a Chromium (it was added for the
desktop-hosted agent; see "Native execution when hosted on desktop" above), and
`web-artifacts-builder`, whose two scripts install and run pnpm, npm and parcel.

The MAUI mobile project excludes both by name, so **iOS bundles 15 skills**;
`TensorAgentMauiProjectTests` keeps that exclusion list equal to the failing verdicts
in both directions. The repository's `skills/` directory keeps all 17, because it
is also the skill root of the desktop hosts — the server's
`--skills-dir TensorAgent/skills` and the desktop TensorAgent host's
`--skills TensorAgent/skills` — where their external runtime dependencies can be installed.

These are static runtime checks, not end-to-end workflow passes. The newest packs
are `find-skills`, `grill-me`, `grill-with-docs`, `tdd` and `handoff`. The last
three audited workflows were qualified with Gemma 4 E4B, 16K context and 24 tool
rounds; smaller models and lower budgets had retained failures. See the
[audit and actual model coverage](../docs/agent_skills.md#audited-skillssh-bundle)
for provenance, dependencies, sampling and failed candidates.

The skills that cannot run on the phone, and what blocks each (three more upstream
ones — `academy-guide`, `discernment-nudge`, `brand-guidelines` — pass the checker and
were unbundled anyway, because they instruct the model on behalf of another product in
every turn):

| Skill | Blocked by |
| --- | --- |
| docx, pptx, xlsx | the validators shell out to LibreOffice (`lxml` and `defusedxml` are now bundled; those were the other blocker) |
| pdf | `pdfplumber` is missing, and `pdf2image` shells out to poppler |
| skill-creator | `subprocess`, `webbrowser` |
| webapp-testing | `playwright` needs a browser engine |
| playwright | Node.js/npm and native browser processes; supported by the desktop process backend, left out of the app bundle |
| web-artifacts-builder | pnpm, npm and parcel; left out of the app bundle (the desktop hosts still get it) |
| mcp-builder | an MCP server needs a process and a socket |

Importable is not the same as usable: `subprocess` is in the standard library and
still cannot work here, so the checker tests unavailability before availability.

**Three upstream skills were unbundled, and one was written.** `academy-guide`,
`discernment-nudge` and `brand-guidelines` came from another product and said so in
every turn: the first told the model to recommend courses from Claude Academy on any
"how do I" question, the second to append follow-up questions to every substantive
reply, the third to apply Anthropic's brand colours. A description is read on every
turn whether or not the skill is used, and those three were imperatives aimed at the
model, in an app that is not a Claude product; two of them also sat at the head of the
alphabet and took half the catalog budget. In their place there is `market-data`,
which asks a structured JSON endpoint for the day's gainers, losers and most-traded
shares, or a quote for named symbols, and can write the rows straight into a
`make_pptx.py` spec. That is where a task-specific recipe belongs: a skill is injected
only when the request matches it, so it cannot bias the turns that do not.

**The switch.** The skills sheet carries a master toggle above the list. Off is not
"nothing is ticked": `ServerHostingOptions.SkillsEnabled` makes the request planner
build no skill plan at all, so no skill is declared to the model and none is reachable.
That is what the switch is for — every available bundled skill announces itself in every
prompt, which on a phone is thousands of tokens on every turn of every chat, and a user
who wants a plain assistant should be able to have one. It removes skills only: the code
tools stay while "Run code" is on, and the sub-agent tools follow the separate
"Sub-agents" switch, whatever this one says. It
applies to the next message, not the next launch.

**`research` was rewritten.** The old one had a search script that was a client for
an endpoint the user was expected to configure, plus one unauthenticated fallback
that answers a phone with a challenge page more often than with results — so every
research request began by asking the person who wanted research to supply the URLs.
The new one asks nine keyless, machine-readable services at once (Wikipedia,
DuckDuckGo, Marginalia, Hacker News, arXiv, Crossref, GitHub, Stack Overflow, Google
News' RSS), merges what they say, reads the best pages, and writes a dossier with
every source cited. Results are ranked by how much of the question the title and
snippet cover, then by how many independent indexes named the same page: agreement
between indexes that share no crawler is the only quality signal available without a
ranker, and relevance is what stops a keyword index's confidence outranking it —
asked "what is the Kessler syndrome and is it happening", MediaWiki's first answer is
the article on mental disorders. `analyze.py` then sorts the collected sources into
those that state a claim, those that state it with a denial or a hedge nearby, and
those that never mention it, quoting the sentence and the source for each.

Providers fail individually and often; that is designed for rather than hidden. A
challenge page is detected and refused by name rather than parsed, because the
alternative is reporting an engine's own navigation as the user's sources.

## Languages

There are eight: `en`, `zh-Hans`, `zh-Hant`, `ja`, `ko`, `es`, `fr` and `de`
(`UiLanguages.Supported` in TensorAgent.Sharing). A system language tag maps to one of
them by its language subtag. Chinese is mapped by script and region: `zh-Hant`, `zh-TW`,
`zh-HK`, `zh-MO` and Cantonese map to Traditional Chinese, and any other Chinese tag maps
to Simplified.

| Text | Where it is |
| --- | --- |
| Native screens and the host's messages | `src/TensorAgent.Core/Localization/<tag>/<area>.json`, read with `Loc.T` and `Loc.Plural` |
| The chat page | The same tables, served as `/i18n.js?lang=<tag>`. The markup carries `data-i18n`, `data-i18n-placeholder`, `data-i18n-title` and `data-i18n-aria-label`; the script calls `t()` and `tn()` |
| The share extension, and the drafts the app composes from what was shared | `src/TensorAgent.Sharing/Localization/<tag>/share.json`, read with `ShareStrings` |
| Permission prompts | `src/TensorAgent.Maui/Platforms/{iOS,MacCatalyst}/Resources/<tag>.lproj/InfoPlist.strings` (the two files are identical) |
| The share extension's name in the share sheet | `src/TensorAgent.ShareExtension/Resources/<tag>.lproj/InfoPlist.strings` |

How the tables work:

- A table is a flat JSON object, and a key's first segment is its file's name
  (`settings.sandbox.runCode.title` is in `settings.json`). A key a language lacks falls
  back to English.
- Placeholders are named (`{model}`, `{count}`).
- Counted text has `.one` and `.other` keys, chosen by each language's plural rule
  (`StringCatalog.PluralCategory`, mirrored in `WebUi/i18n.js`).
- Numbers and dates the interface formats itself use `Loc.Culture`, which is never set as
  the thread's culture.

The share extension cannot read the app's settings. So the app writes the choice to
`ui-language.txt` at the root of the App Group container, and the extension resolves it
against the same system languages.

Some text stays English whatever the user picks:

- the logs;
- everything the model reads: system prompts, tool descriptions and results, and refusals
  it is meant to act on;
- text the page compares with the model's or a tool's output;
- protocol values.

**Adding a string.**

1. Add the key to the English table, in the order the text appears on screen.
2. Use it from the code as a literal: `Loc.T("area.key")`, `t('area.key')` or
   `data-i18n="area.key"`.
3. Add it to every other language.

**Adding a language.**

1. Add it to `UiLanguages.Supported`. Extend `Match` too if its tags need more than the
   first subtag.
2. Give it a plural rule in `StringCatalog.PluralCategory` and in `i18n.js`.
3. Write every table and the three `InfoPlist.strings` files.
4. Add the tag to `CFBundleLocalizations` in the three `Info.plist` files.

`LocalizationTests` fails, naming each gap, until all of that agrees. It checks that:

- every language has every English key, with the same placeholders;
- every key the code asks for exists, and every key is asked for by some code;
- text the page repaints, and a menu row and the screen it opens, read the same;
- the system's files and the bundles' language lists match the tables;
- the running host follows the system on first launch, keeps each explicit choice after
  a restart, and follows the system again after choosing "System";
- refreshing the chat keeps unsent drafts and waits for a shared send's acceptance;
- page string responses keep their language and text consistent during concurrent switches.

For simulator checks of system detection, the Settings picker and relaunch persistence,
use `python3 ../eng/validation/verify-tensoragent-languages.py --help` from this directory.
The tool creates an isolated simulator and keeps logs and screenshots in ignored
`docs/validation/`; it does not run model inference or validate a physical device.

## Tests

```
dotnet test TensorAgent/tests/TensorAgent.Tests/TensorAgent.Tests.csproj
```

The project is part of `TensorSharp.slnx`, so `dotnet test TensorSharp.slnx` runs it
together with `InferenceWeb.Tests`.

Knowledge regression suites cover folder and saved-chat import, per-chat collection
selection, source previews, cited-only thumbnails, and extraction/store contracts in
`TensorAgent.Tests`, `TensorSharp.Knowledge.Tests` and `InferenceWeb.Tests`.
`ChatSteeringTests` and the CLI/WebUI steering tests cover cancellation, ordered
successors, saved partial output and replay using controlled producers. The
[knowledge layout probe](../eng/validation/tensoragent-knowledge-layout.py) and
[steering probe](../eng/validation/validate-webui-steering.mjs) exercise the browser UI.
These probes use controlled API/SSE fixtures and do not establish real-model
inference or native keyboard/folder-picker coverage; live-model and OCR runs have
their own prerequisites and recorded scope in the knowledge guide.

Hermetic by default. These groups need something the machine may not have and say
so rather than passing silently:

| Set | Enable with |
| --- | --- |
| Live CPython | `TENSORAGENT_PYTHON_ROOT=<a staged slice or a CPython 3.13 prefix>` |
| End-to-end chat | `TENSORAGENT_TEST_MODEL_DIR=<a directory of catalog GGUFs>` (and `TENSORAGENT_TEST_MODEL_FILE` for a differently named copy) |
| Metal lifetime | the same weights, plus a Mac whose GgmlOps was built with ggml_metal |
| Image, audio and video input | `TENSORAGENT_TEST_MODEL_DIR` holding a multimodal catalog entry and its projector (`TENSORAGENT_TEST_MMPROJ_FILE` for a differently named projector) |
| Image editing | `TENSORAGENT_TEST_IMAGE_MODEL_DIR=<a Qwen-Image-2.1 DiT GGUF, its VAE, a Qwen3-VL-8B text encoder and its mmproj>` |
| Video generation | `TENSORAGENT_TEST_VIDEO_MODEL_DIR=<a Wan DiT GGUF, its VAE and a umt5-xxl encoder>` (`TENSORAGENT_TEST_VIDEO_MODEL_FILE` picks one DiT) |
| The open web | `TENSORAGENT_ALLOW_NETWORK_TESTS=1` — these ask the real internet a real question |
| Desktop process backend | macOS, Linux or Windows with a working OS sandbox and shell, plus Node.js for three of the four `DesktopAgentHostTests` |

`TENSORAGENT_TEST_BACKEND` chooses the backend for the three media sets: the input
tests default to the CPU, the image-editing and video-generation ones to Metal.

The LoRA plug-in tests (`LoraCatalogTests`, and the sheet's in `AgentAppHostTests` and
`WebUiPageTests`) are hermetic: an installed plug-in is files of its pinned sizes. Whether
the real files load is `InferenceWeb.Tests`' `RealArticleLoras_LoadCompletelyAgainstTheCheckpoint`,
with `TENSORSHARP_QWEN21_LORA_DIR` pointing at the app's `Library/Caches/TensorAgent/loras`
and `TENSORSHARP_QWEN21_DIT` at its Qwen-Image transformer GGUF. Its rank-256 Viggle Turbo
row needs a file the app does not ship, so against that folder it fails with
FileNotFoundException; the original twelve catalog adapters passed that validation.

None of this runs in CI. `.github/workflows/pr-unit-tests.yml` runs `InferenceWeb.Tests`,
whose `TensorAgentMauiProjectTests` read the MAUI head's project file, `Info.plist`,
entitlements, share extension and native export manifest; `TensorAgent.Tests` is not run
there, and no workflow builds the iOS app.

The live-CPython classes share one queue (`LivePythonCollection`). There is exactly
one interpreter per process and one sandbox policy inside it, so running those
classes in parallel had each overwriting the others' permissions: twenty-one tests
failed with messages naming a different test's temporary directory, and a machine
that had staged an interpreter looked broken while one that had not passed the whole
suite.

`WebUiPageTests` RUNS the page. `tensoragent.js` is loaded into JavaScriptCore on
top of `PageDom.js` — a DOM the size of what the script touches, plus a fetch that
answers from a table and records every request — and then driven the way a person
drives it: attach something, send it, reopen the chat. Everything else that guards
that file reads it as text, which cannot answer whether a photo comes back when a
saved chat is opened again. It did not, and six of those seven tests fail against
the version before the fix.

The Metal set is about teardown rather than answers. ggml-metal's device is a C++
static whose destructor asserts that every residency set has been handed back, so a
buffer our side forgets to release does not fail a test — it aborts the process at
exit, after the run reported success. These load, generate, unload and switch on
Metal and measure the device allocation directly, which is both the mechanism behind
that assert and what a phone runs out of. They will not fall back to the CPU, where
none of it exists; without Metal they skip and say so.

The end-to-end set loads a real model and drives the real API: a question answered,
a four-turn conversation, cache reuse and its invalidation, a conversation that
survives a restart, an aborted generation, and a throughput floor. It runs on the
CPU, so budget half an hour for it and do not rebuild the test project while it is
running — that overwrites the assembly under the running host and the failure looks
exactly like a native crash.

Two sets are worth naming because of what they are written against rather than what
they need. `ModelDownloadManagerTests` drives real HTTP transfers through a loopback
range server and asserts the property the whole download rework exists for: a watcher
that walks away does not take the transfer with it. `UploadNamingTests` and the two
upload tests in `MediaRoutesTests` pin the other end of "Upload failed (400)" — a
photo whose name has no extension is placed from its own bytes, and something nobody
can identify is still refused with a sentence a person can read.

No test here makes a MiniMax-H3 clip. `VideoTurnsTests` pin which message becomes which
request for which checkpoint and how the video service's frames reach the page and the
saved chat; `MiniMaxH3CatalogTests` that one entry contains both denoisers and their shared
companions; and `SharedFileLinkTests` that a shared file is linked rather than fetched; and `LoopbackRangeTests` the ranges and HEAD, through the
real routes. The clip itself is checked against the running Mac app by `chat-e2e.py`'s
`film`, `animate` and `reference` scenarios (see "On a Mac").

### Measured

Gemma 4 E4B Q8_0, CPU backend, on a development Mac. The point of these numbers is
the shape, not the absolute value — a phone with Metal is a different machine.

| Turn | Prompt tokens | Reused | Reuse |
| --- | --- | --- | --- |
| 1 | 2812 | 0 | 0% |
| 2 | 2932 | 2908 | 99.2% |
| 3 | 3019 | 2996 | 99.2% |
| 4 | 3105 | 3082 | 99.3% |

Only the new message and the previous answer are processed on each turn. Rewriting
an earlier turn invalidates from the point the histories diverge, and the model then
answers from the rewritten history. (Starting a new chat used to drop reuse to zero
as well; see the next section for what changed.)

### Memory on the phone

A jetsam kill leaves no stack and no message, so the app now writes the two numbers
the kill is decided on: what the process is charged (`phys_footprint`) and what the
device has wired and free (`host_statistics64`), after a load, after the warm-up,
every half minute of a turn, after it, and at a memory warning (`ProcessMemory`;
`/api/agent/engine` carries the same line). The second number is the one that
matters. The weights are a file mapping that Metal wires while the model is loaded,
and wired file pages are charged to the machine rather than to the process, so a
5 GB model reads as nothing in the footprint and as +5 GB in the wired total. Every
jetsam report the phone kept showed the app at 2-5 GB with the device at 8-10 GB of
its 12 GB wired.

What the engine holds beyond the cache a turn is using is set in `EngineMemoryPolicy`
on every load, and each value is measured: caches start at 2,048 tokens and grow
(`TS_KV_INITIAL_TOKENS`); a request pre-reserves at most 1,024 tokens of reply beyond
its prompt, in 2,048-token steps (`TS_KV_GENERATION_RESERVE_MAX`); one finished
conversation stays resident on a phone (`TS_RETAINED_FUSED_CACHE_MAX=1`; a computer keeps
up to eight states, as many as a sixteenth of its memory holds, so that a chat gone back
to, or a document asked about in a new chat, is not read again:
`TS_PREFIX_CACHE_ISOLATION=shared`), plus the shared-prefix
checkpoint (`TS_PREFIX_CHECKPOINTS_MAX=1`, set at launch; the engine's default is two);
nothing is parked (`TS_KV_HOLDER_POOL_MAX=0`). The same call sets `MAX_CONTEXT` and
`KV_CACHE_DTYPE` from the catalog entry or the user's settings. (The reply length
setting used to decide the reservation: at its
top rung, 262,144 tokens, every request reserved the whole 32k window, host copy and
Metal mirror both.) ggml-metal's residency set is off on the phone
(`GGML_METAL_NO_RESIDENCY=1`, set at launch unless the launch environment already sets
it; `0` keeps the set), so the weights can be reclaimed while a tool runs, and a solo
prompt is prefilled in 1,024-token chunks (`TS_SCHED_SOLO_PREFILL_CHUNK`, also set at
launch). TensorSharp shares complete flash-attention
workspaces after their final consumers finish, reducing the persistent graph's
allocation while building unchanged upstream ggml (see
[allocation and benchmark details](../docs/perf/ggml-without-patches.md)). The memory warning now asks the engine to release what only
serves the next request's speed, on the engine's own thread between steps.

Measured on the Mac with the phone's settings and the research-then-slides prompt
that was killing the app (`--scenarios agentic --network`), footprint at the end of
the turn: Qwen3.5 9B IQ4_XS 3.7 GB before, 1.7-1.8 GB after. On the
iPhone 17 Pro Max with the user's own settings, the same prompt runs past 24,000
tokens of context at a 1.7 GB footprint where it used to die.

### The first message of a launch

TensorAgent uses the radix KV prefix cache by default, through the same engine as
TensorSharp.Server and TensorSharp.Cli. Prefix lookup respects the model's cache
capabilities, conversation scope, and media boundaries. The phone's existing
retention limits still apply, and memory warnings release idle cache payloads.
`TS_SCHED_PREFIX_CACHE=0` disables runtime prefix reuse.

Every chat starts from a copy of the model's state at the end of the prompt they all
share, but in a fresh process that state has to be made first: the warm-up after a
load prefills it, and on the phone that is 36-48 s for Qwen3.5 9B, which a first
message sent sooner pays in full. The checkpoint is now
written to `Library/Caches/TensorAgent/prefix-cache/<model id>/` the first time it is
taken, once the engine is idle (`PrefixCheckpointFileStore`) and read back by the next load
(`IPrefixCheckpointStore`, consulted by the engine at admission), so the first
message of every later launch clones it like any other new chat. A file is named
and checked by the model's K/V identity and the exact prefix tokens, written under a
temporary name and renamed, and at most two are kept per model, the least recently
used evicted first; one that no
longer describes its model is deleted and the prefix is prefilled and saved again.
Deleting a model deletes its checkpoints. Checkpoints, in memory and on disk, exist
for the Gemma 4 and `qwen35`-architecture entries (Gemma 4 E2B, E4B and 12B, Qwen3.5
9B, Bonsai 2 27B). The same idea as
llama.cpp's prompt-cache files, scoped to the one prefix the app cares about.
`benchmarks/TensorAgentTtftBench --scenarios restore`, run twice against the same `--root`, measures the difference;
on the Mac (M5 Pro), first message of a launch, no warm-up waited for:

| Model | Cold launch | Next launch | Checkpoint file |
| --- | ---: | ---: | ---: |
| Qwen3.5 9B IQ4_XS | 5.51 s | 0.41 s | 102 MB, restored in 39 ms |

On the iPhone 17 Pro Max, Qwen3.5 9B: the first launch wrote 117 MB in 386 ms after a
54 s cold first message; the next launch restored it in 44-284 ms and the warm-up (a
full first request, one-time graph builds included) took 1.2 s on the Release build
where it took ~40 s before. A message sent after that warm-up starts in ~0.6 s.

`PrefixCheckpointExactnessTests` proves the restored copy is the model: a chat started
from it produces the same tokens as a cold prefill, on Metal, for Qwen 3.5 and Gemma 4.

### Speculative decoding

Every turn is decoded speculatively unless the "Speculative decoding" switch in
Settings is off: a drafter guesses a few tokens ahead and the model
verifies them in one batched forward, so the answer is exactly what plain decoding would have
produced and it arrives in fewer forwards. The drafter is the model's own draft head
when the catalog lists one and it is downloaded with the optional files (Gemma 4 E4B
and 12B; a model installed before this change gets it with its next optional
download, and the head attaches at the next load), and otherwise a lookup over the
conversation's own tokens (n-gram), which
needs no weights and pays where an agent turn quotes a file, a tool result or an
earlier answer. `SpeculationPolicy` hands both to the engine at load time, through
the same environment the CLI's `--draft-model` and `--spec` use, and the engine's cost
governor parks drafting while it measures as a loss. Both catalog families
speculate on the app's cached-holder path: Gemma 4 with its draft head when the
optional file is downloaded (n-gram otherwise), Qwen 3.5 with n-gram. Measured on
the Mac host with the phone's settings, quoting or echoing text runs 1.6-2.5x plain
decoding and free prose stays within about 5% (Qwen) to 15% (E4B with the draft
head) of it. On an iPhone 17 Pro Max (`scripts/bench-spec-device.sh`) quoting runs
1.2-1.9x, prose 0.8-1.0x, and each turn's first token costs 0.1-0.6 s more with the
setting on; leave it off for chats that are mostly free prose.

The switch applies to the running engine at once, from the next reply: the Settings
page applies it through `AgentAppHost.ApplySettings`, which hands the engine the new
choice through `UpdateSpeculation`, instead of waiting for the next model load. A
`TS_SPEC` or `TS_SPEC_TYPE` set in the launch environment still wins over the switch.
To measure it on the phone,
`scripts/bench-spec-device.sh` deploys the app, launches it with
`TENSORAGENT_SPEC_BENCH=1`, and pulls back `Library/Caches/TensorAgent/logs/specbench.log`:
the same four turns under plain and speculative decoding, twice each, with prefill and
decode rates per turn (`SpeculationBench`). The Mac host benchmark runs the same turns
as `TensorAgentTtftBench --scenarios spec`, and `--no-spec` gives the other half.

Measured on the Mac (ggml_metal, greedy, plain → speculative, streams identical):
Gemma 4 E4B with its draft head 46 → 92 tok/s; Qwen 3.5-9B with n-gram 31 → 86 tok/s
on an answer that quotes a file and 31 → 27 on prose; Gemma 4 E2B with n-gram 81.5 →
80.9 on prose. Two engine faults this depended on are fixed in the same change: the
executor re-armed speculation on every prefill chunk (so any prompt longer than the
phone's 1024-token chunk lost its draft head), and a rejected verify window left
stale rows in Gemma 4's sliding-window cache
(`Gemma4SwaRollbackExactnessTests`). `benchmarks/AgentTurnBench` measures all of it.

### Every conversation shape, on Metal

`benchmarks/TensorAgentTtftBench` starts the real app host on the Mac with the phone's
settings: catalog context and K/V budget, 1024-token solo prefill chunks and the
bundled skill roster. The tables below used thirteen packs; today's source has 17,
of which 15 are bundled on iOS. Skill imports/removals and later tool declarations
have changed the prompt, so these historical timings do not measure the current
roster. The benchmark loads a catalog model on Metal the way tapping "Use" does and
drives `/api/chat` exactly as the page does through every shape a conversation takes. It
prints, for each turn, the first-token time, the prompt size, how much of it the KV
cache served, and — next to any turn that reused nothing — the engine's own line
saying why. Run it with `--model <catalog id> --source <dir with the entry's files>`
(or `--weights <gguf>`), and `--warm` to let the prefix warm-up finish first, as a
user who takes a few seconds to type does.

Gemma 4 E2B Q8_0, ggml_metal, M5 Pro, 2026-09-07, first token / prompt reused:

| Turn | Before | After |
| --- | --- | --- |
| First turn of the first chat | 2.03 s / 0% | 0.16 s / 99.7% (warm-up) |
| Follow-up in the same chat | 0.10 s / 99.6% | 0.11 s / 99.6% |
| First turn of a NEW chat | 1.50 s / 0% | 0.11 s / 99.6% (checkpoint) |
| Turn after the user tapped Stop | 0.08 s / 99.4% | 0.08 s / 99.0% |
| Turn after a tool round | 1.52 s / 0% | 0.14 s / 95.9% |
| Thinking toggled on, same chat | 1.52 s / 0% | 1.55 s / 0% — Gemma 4's template puts the thinking marker at the top of the system turn, so that prompt shares nothing with the other mode |

Qwen 3.5 9B Q8_0, same machine:

| Turn | Before | After |
| --- | --- | --- |
| First turn of the first chat | 5.76 s / 0% | 0.29 s / 99.7% |
| First turn of a NEW chat | 4.95 s / 0% | 0.25 s / 99.6% |
| Thinking toggled on, same chat | 4.99 s / 0% | 0.23 s / 99.5% |
| Turn after the user tapped Stop | 5.17 s / 0% | 0.36 s / 99.2% |

The checkpoint is a copy, so it had to be proved a faithful one:
`InferenceWeb.Tests/PrefixCheckpointExactnessTests` generates greedily from a chat
started on the clone and from a cold prefill of the same prompt and requires the two
token sequences to be identical. Both families pass on Metal. Its first version
failed on Gemma 4 for a reason worth knowing: the engine's older trick of continuing
the live cache by rewinding up to sixteen trailing tokens is not exact on a
sliding-window model — the rewound tokens' keys stay in the ring where the window's
oldest positions should be, and a 15-token rewind changed the answer from its fifth
token. The engine now prefers a retained state or a checkpoint whenever one covers
the prompt exactly, and keeps the rewind only as the fallback.

### In the simulator, with a real model

The same Gemma 4 E4B Q8_0, linked into the simulator's model directory and loaded
through the app's own routes, answering through the app's own chat stream:

| | Prompt tokens | Reused |
| --- | --- | --- |
| Turn 1 | 5189 | 0 |
| Turn 2 | 5238 | 5221 (99.7%) |

The transcript was written to the app's container and listed by
`/api/agent/conversations`. Throughput there is not worth quoting: the simulator
has no Metal, and the prompt is large because every bundled skill (twelve at the time,
a different set from today's) declares itself; the declared tools differed too (the
five sub-agent tools came later).

## What has not been verified

Stated plainly, because the rest of this file is written as though everything was
checked and these were not:

- **Downloading in the background.** The manager, the routes and the resume are
  covered by tests that move real bytes. The background-task assertion has run on a
  device — a download kept arriving after the app was sent to the background (see "On
  a physical iPhone" below) — but a transfer that iOS actually stops, and the resume on
  `willEnterForeground` that follows, have not: neither can be exercised in a simulator
  that is never suspended, and how long iOS actually grants is a property of a real
  device under real memory pressure.
- **Using the computer.** The tools were checked with real programs on Linux (X11). On a Mac only
  the parts that need no permission were run, in a test program. The permission's dialog, the use of
  other programs and the row of the Computer server have not been tried in the Mac app.
- **The native picker's own file names.** `UploadNaming` is tested against the shapes
  iOS produces (a stem with no extension, no content type, HEIC and MP4 bytes behind
  the same absent name), but the picker itself has only been run by hand.
- **Spoken replies in the app.** The page's switch, live playback, player, Save link and the
  recorded transcript are tested in JavaScriptCore with a fake AudioContext and on the host
  (`SpokenReplyPageTests`, `SpokenReplyRecordingTests`); the same `/api/chat` route was run against
  LFM3-Omni and both Sophon-Realtime models on TensorSharp.Server, the latter with the files as their entries
  lay them out. Sophon-Realtime v2 was also run from its entry on TensorAgentHost, the app's host without its window: typed
  chats, tools, spoken questions and spoken replies. Its pictures, and voices from recordings, were measured on
  TensorSharp.Server. Neither model was run in the app itself. Playback inside the app's WKWebView, the iOS save picker, the
  Mac app's and Windows' save dialogs for a WAV were not run.
- **Pictures on a phone.** The page makes and edits pictures through `/api/chat` with
  Qwen-Image 2.1, which needs the 24 GB memory tier and was measured in the Mac app;
  no image has been generated on iOS. `/api/image-edit` remains bound to the same
  service the desktop uses, with the LoRA plug-ins the user chose, but nothing on the page
  calls it, and `/api/image-generate`, the desktop page's text-to-image route, is not bound
  in the app.
- **A picture turn's question, reached from a real answer.** A turn asks which reading
  was meant only when the image model's answer about what to do is within 0.15 of a tie,
  and stand-in answers check what it does then (`ImageTurnsTests`). The real Qwen3-VL-8B
  never came that close: 14 follow-ups written to be ambiguous, in four languages, led by
  0.24 at the least (`ImageTurnsRealModelTests`). So the question and its buttons have not
  been shown for a real answer, and whether 0.15 is the right line is not measured.
- **LoRA plug-ins beyond the prompts tried.** Each of the original twelve made pictures in the app
  from the prompts and photos `chat-e2e.py` sends, and the two box-driven edits were also run
  on their authors' example photos. Object Remover failed on one of its two. How each fares
  on other subjects is up to the plug-in, and nothing here measures it. The two newly added
  adapters have separate Unsloth Q5_K_S image and HTTP-route validation; their Q8 adapter-specific quality and latency remain untested.
- **Qwen3.8 Flash Next beyond the recorded configurations.** UD-Q2_K_XL was measured
  in the Debug app on one 48 GB M5 Pro. A Mac with more memory gets a different expert
  placement plan, which nothing here has measured; the Q2 entry retains its 48 GB tier.
  UD-IQ1_M's upload of October has Windows server validation at 32 GB system RAM and 16 GB CUDA VRAM,
  but no recorded Mac/Metal or TensorAgent app end-to-end validation. Its 32 GB tier
  remains experimental. Nor has the app's own downloader fetched the Q2 package:
  the 78.9 GB of October's three shards were downloaded
  with `curl` and hard-linked into the app's store. How the store counts a split's shards
  is covered by `Qwen38FlashNextCatalogTests`.
- **Clips on a phone.** The MiniMax-H3 entry needs the 32 GB memory tier and
  were measured in the Mac app. No video model fits a phone, so none is offered there, and
  no clip has been played by iOS's media loader (WebKit's playback was checked in the
  Mac app). `/api/video-generate` stays bound as part of the shared surface, but nothing
  on the page calls it.
- **Sub-agents on the phone.** Delegation is offered in every chat while the
  "Sub-agents" switch is on (see "Sub-agents, on by default, with a switch"), but no delegated turn on a phone or in the
  simulator is recorded, and nothing has measured what up to three concurrent
  children cost in memory or time on a 12 GB device.
- **iOS 27.** The scene-lifecycle change that fixed the launch crash with the iOS 27
  SDK is in the build, but the only device run recorded is on iOS 26.6.1.
- **Package installation.** `WheelInstaller` refuses without the network switch and
  accepts only pure-Python wheels; the accepting path has not run on iOS. A request
  for a package the bundle ships (numpy, Pillow, lxml, python-pptx, python-docx, …)
  never reaches it: the installer answers for the bundle first.

- **The first-token numbers ON THE PHONE after the 2026-09-07 cache work.** Every
  figure in "Every conversation shape, on Metal" is from a Mac driving the real app
  host; the phone was not reachable that day. The phone numbers recorded since are
  the warm-up and persisted-checkpoint times in "The first message of a launch"
  (Qwen3.5 9B) and the speculation benchmark in
  "Speculative decoding"; none covers the per-shape table. The Debug build carries a probe for
  exactly this: launch with `TENSORAGENT_TTFT_CHECK=1` (and `TENSORAGENT_USE_MODEL`)
  and read the four `ttft` lines off `devicectl device process launch --console` —
  first chat, follow-up, new chat, follow-up. The shape to expect is the Mac's; the
  absolute times are the phone's.

### On a physical iPhone

An iPhone 17 Pro Max (A19 Pro, 12.26 GB, iOS 26.6.1), Debug build, installed with
`devicectl`:

```
engine probe   backend=GgmlMetal  ggmlMetalAvailable=true  gpu="Apple A19 Pro GPU"
               reason: ggml-metal on Apple A19 Pro GPU (MTLGPUFamilyApple7 present)
memory tier    physical memory 12.26 GB -> catalog tier 12 GB
self-test      all fourteen pass, including all seven CPython checks
gestures       all seven uicheck lines pass in the phone's own WKWebView
model load     gemma-4-E2B-it-Q8_0 (4.63 GB) + projector on ggml_metal in 22 s
a whole turn   prompt -> shell tool -> in-process CPython -> answer, recorded to the
               conversation store on the device
downloads      157 MB fetched in 40 s, still arriving after the app was sent to the
               background, cancelled cleanly, and the app was not terminated by iOS
away mid-decode
               Qwen3.5-9B: the engine parked on the gate twice (21.9 s and 12.2 s away),
               resumed each time, finished a 4,093-token answer with no fault, no
               restart and no rebuild; the next answer worked
away mid-prefill
               left 1 s after the answer was asked for: the GPU refused the step
               ("cannot recover in this process"), the turn was marked, the retry
               waited behind the gate, the backend was rebuilt and Qwen3.5-9B reloaded
               in 2.2 s, the 519-token answer finished (1 restart, 1 rebuild); the
               next answer worked
```

Both of the last two are `scripts/verify-background.sh device` (and `sim`, where the
gate is proved but no refusal can occur): it launches a Debug build with
`TENSORAGENT_BACKGROUND_CHECK=1`, brings Settings to the front once tokens are flowing
(`LEAVE_DURING=prefill` leaves the moment the answer is asked for, with a long prompt),
brings the app back, and reads `logs/background.log`. On the simulator pass
`TENSORAGENT_BACKGROUND_TOKENS=120`: a 4,096-token answer takes hours on its CPU.

`CHECK=page` runs the same transition through the real WebView instead of the host's
own HTTP client: the prompt is typed into the page (`TENSORAGENT_DEMO_PROMPT`), the app
is sent away for `AWAY_SECONDS` (720 by default on a device — long enough for iOS to
suspend the app and reclaim its sockets; the simulator never reclaims them and proves
only the page's side), and what is asserted is what the user sees: `pagecheck ok N
chars on screen in 1 bubble after the turn ended, page idle`, plus the host's own
`foreground: loopback listener alive|DEAD; ...; rebound on port N` line and the absence
of `Could not open the shared item`. The page's transport diary (`page (foreground):
{...}`) lands in the same trace.

Two things that run only here and nowhere else: the device slice of the engine (the
simulator's has no Metal at all) and the device staging of CPython, where every
compiled extension module is a signed framework rather than a `.so`.

### On-device self-test

Debug builds run a self-test at launch and log one line per check, because the
failures that matter here are not compile errors — an interpreter that links but
cannot find its standard library produces an app that starts perfectly and fails on
first use. On the simulator all fourteen pass:

```
ok shell: HELLO                 ok python:lxml: 3.0 <o>2</o>
ok shell:files: ab              ok python:pptx: 1
ok shell:awk: 6                 ok python:docx: 1
ok python: {"v": [3, 13]}       ok node: 2,4,6
ok python:stdlib: stdlib ok     ok node:print: 2
ok python:numpy: 3              ok sandbox:write: Permission denied
ok python:pillow: (2, 2)        ok sandbox:network: network access is disabled by the user
```

`python:lxml` parses, evaluates an XPath and runs an XSLT transform, which touches
all of etree's static libxml2/libxslt linkage at once; `python:pptx` and
`python:docx` each write a document and read it back.

### The composer, in real WebKit

The page's behaviour is the half of this app no unit test can reach: it is JavaScript
in WKWebView, and "is the hold-to-talk button visible" is a layout question with no
answer anywhere else. `TENSORAGENT_UI_CHECK=1` synthesises the gestures in the running
app and logs one line per assertion, which `verify-sim.sh` asserts on:

```
uicheck voice-switch-gone ok
uicheck reasoning-is-a-setting ok
uicheck skills-moved-to-the-menu ok
uicheck activity-above-the-box ok
uicheck a-tap-still-types ok
uicheck holding-the-box-gives-hold-to-talk ok
uicheck the-keyboard-button-returns ok
uicheck the-menu-comes-from-the-left ok
uicheck the-menu-lists-the-saved-chats ok
uicheck a-turn-can-be-taken-back-up ok
uicheck skills-have-a-master-switch ok
```

The menu is measured rather than asserted about — flush with the left edge, narrower
than the window, as tall as it — because a bottom sheet that had merely been renamed
would pass every check that only looked at class names.

### An answer that outlives the screen it was on

```
navcheck leaving the chat with a turn running · <id>=Running 1 frames
navcheck ok away for 20s: frames 1 -> 43, still generating=True
navcheck ok back in the chat, the answer on screen is 190 characters
```

The frame count rising while the chat is not on screen is the whole claim, and it is
the one thing a unit test cannot make: dropping a reader in a test proves the server
keeps going, and says nothing about what iOS does to the WebView. The last line is the
other half — the page found its way back to the turn rather than showing the half
sentence it walked away from.
