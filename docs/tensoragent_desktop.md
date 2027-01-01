# TensorAgent Desktop user guide

[English](tensoragent_desktop.md) | [中文](tensoragent_desktop_zh-cn.md)

TensorAgent runs AI models on your computer. This guide takes you from downloading
the Mac or Windows application to your first chat, attachments and optional code
tools, including a reusable personal knowledge library. You do not need to build
TensorSharp or install the .NET SDK to use the desktop packages. Model weights
are downloaded separately inside the app.

**[Download the signed and notarized Mac DMG](https://github.com/zhongkaifu/TensorSharp/releases/download/v2026.12.09/tensoragent-desktop-2026.12.09-osx-arm64.dmg)** · [SHA-256 checksums](https://github.com/zhongkaifu/TensorSharp/releases/download/v2026.12.09/SHA256SUMS-tensoragent-desktop-2026.12.09-osx-arm64.txt)
**[Windows x64 downloads](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09)** · [All release assets](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09) · [Source builds and measured coverage](../TensorAgent/README.md)

Choose an asset named `tensoragent-desktop-` (not the CLI or Server archive).
The desktop packages include the .NET runtime and native inference libraries.
This guide also covers current source; some features are version-dependent.

## 1. Choose your download

`<version>` below is the release tag without its leading `v`. For example, a tag
`v2026.12.09` uses `2026.12.09` in the filenames.

| Your computer | File to choose | Other formats |
|---|---|---|
| Apple Silicon Mac (M1 or later), macOS 14 or later | `tensoragent-desktop-<version>-osx-arm64.dmg` | `.pkg` installer or `.zip` app bundle |
| Windows x64, CPU / AMD / Intel graphics | `tensoragent-desktop-<version>-win-x64-cpu.msi` | `.zip` portable folder |
| Windows x64 with a compatible NVIDIA GPU and driver | `tensoragent-desktop-<version>-win-x64-cuda.msi` | `.zip` portable folder |

The Windows CPU package runs inference on the CPU; it does not include a Vulkan
backend. The CUDA package includes CUDA runtime libraries, but the NVIDIA driver
must be installed separately. Use the CPU package if you do not have a compatible
NVIDIA GPU. The Mac package uses Metal with CPU fallback. Intel Mac and Windows
ARM64 Desktop packages are not produced by this workflow.

The Windows packages need an x64 CPU with AVX2 (Intel Core from 2013, AMD Ryzen,
and later). AVX-512 is not required. Packages up to v2026.12.09 took the CPU of the
build machine instead: many of them, both v2026.12.09 packages included, crash on a
CPU without AVX-512; see [troubleshooting](#troubleshooting).

Windows builds declare Windows 10 version 1809 (build 17763) as their minimum.
Use a Windows version that still receives updates, such as a supported Windows 11
installation, and install the [Microsoft Edge WebView2 Evergreen Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/)
if it is missing. The app carries its .NET, Windows App SDK and Visual C++ runtime; WebView2
is a separate prerequisite. See Microsoft's [WebView2 requirements](https://learn.microsoft.com/en-us/windows/apps/develop/ui/controls/webview2).

**Memory and storage:** the current catalog starts at **12 GB physical system RAM**
(unified memory on a Mac). An 8 GB machine has no eligible built-in model.
Check each entry on the Models page. Large experimental models can require hundreds of GB.
GPU VRAM and free disk space are separate requirements. Allow enough free space
for the application, the download size shown on the model card, and generated
files. The smaller chat models still download roughly 5–6 GB with their companion
files; image and video models need much more. Start with an eligible small chat
model before trying media generation.

Each platform also publishes
`SHA256SUMS-tensoragent-desktop-<version>-<variant>.txt`, where `<variant>` is
`osx-arm64`, `win-x64-cpu` or `win-x64-cuda`. Download the matching checksum file.
To check a package, replace `VERSION` in one of these examples with your download's
version and compare its hash with that file:

```bash
# macOS Terminal, in the folder containing your download
shasum -a 256 "tensoragent-desktop-VERSION-osx-arm64.dmg"
```

```powershell
# Windows PowerShell, in the folder containing your download
Get-FileHash ".\tensoragent-desktop-VERSION-win-x64-cpu.msi" -Algorithm SHA256
```

The [v2026.12.09 Mac release](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09) is Developer ID signed,
Apple-notarized and stapled. Older releases may differ: check the matching release
notes and `BUILD.txt`. Windows installers remain unsigned. A matching hash checks
the downloaded bytes but does not replace a trusted publisher signature.

## 2. Install and open

### macOS

1. Download the **DMG**, open it and drag **TensorAgent.app** onto **Applications**.
2. Eject the disk image. Open **TensorAgent** from Applications or Spotlight.
3. The signed release uses the normal macOS downloaded-app confirmation if shown.
   If macOS reports that it cannot verify this release, first re-download it from
   the release page and check the checksum. For a trusted, older unnotarized build,
   see [Apple's app-opening guidance](https://support.apple.com/en-us/102445);
   do not bypass a warning that the app is damaged or may harm the computer.

The **PKG** is an alternative: open it and follow Installer to install
`/Applications/TensorAgent.app`; macOS may request administrator authorization.
For the **ZIP**, extract it and move **TensorAgent.app** into Applications. Choose
one format; they contain the same application. Open the installed copy, rather
than running it from the mounted DMG.

### Windows

1. Download the **CPU** or **CUDA MSI** from the table above. Open it and complete
   the installation for your user account.
2. Launch **TensorAgent** from the Start menu. The installer puts the app under
   `%LOCALAPPDATA%\Programs\TensorAgent`.
3. If Windows displays an unknown-publisher warning, verify the source and checksum
   before continuing. On a managed PC, follow your organization's installation
   policy if it blocks unsigned applications.
4. If the chat window is blank or reports a WebView2 error, install the
   [WebView2 Evergreen Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/)
   and reopen TensorAgent. Choose the **x64** standalone installer for an offline PC.

For the **ZIP**, use **Extract All**, put the complete folder somewhere writable,
and open **TensorAgent.Maui.exe**. Keep its DLLs, runtime files, `webui` and
`skills` beside it. Running only a copied EXE, or opening it inside the ZIP, will
not work. The ZIP uses the same per-user data folders as the installed app.

## 3. Set up a model and send your first message

1. Open **☰ → Settings → App language** if you want to change the interface
   language. The model responds in the language you use in your message.
2. If your system drive is short on space, set **Settings → Storage → Model
   download and cache folder** to an absolute, writable folder, then choose
   **Save folder**. Do this before downloading. Changing the path leaves existing
   files in place; see [Storage and backups](#storage-and-backups).
3. On the empty chat, choose **Choose a model**, or open **☰ → Models**. Read the
   model's input capabilities, RAM requirement, license and download size.
4. Choose **Download** beside an eligible chat model, such as **Gemma 4 E2B** or
   **Gemma 4 E4B (IQ4_XS)**. Keep **Settings → Downloads → Include optional files**
   on if you want the model to understand images. Model downloads need internet
   access regardless of the separate code-tool network setting.
5. Wait for the download and verification to finish, then choose **Use**. Wait
   until loading finishes and the model name appears above the composer. The first
   load and first reply can take longer while the engine prepares its caches.
6. Type `Explain what you can help me with in three short bullet points.` and
   press **Enter** or the send button. **Shift+Enter** inserts a new line. Use
   **Stop** to interrupt a reply and **New chat** to start a separate conversation.

While the model is reasoning or answering, you can type and send another
instruction, such as `Focus on the installation steps.` The composer offers
**Steer response**; sending interrupts the current response and continues with
the conversation, partial answer and your guidance. **Stop** remains available
to interrupt without adding a message. Rapid guidance messages wait for the
previous generation and tool cleanup before the next response starts.

While an answer streams, the chat follows it only while you are at the bottom. Scroll
up to read an earlier part and it stays there; choose the **↓** button above the
composer, or scroll back to the bottom, to follow the answer again. With a model that
speaks (LFM3-Omni or Sophon-Realtime), **Speak replies** plays the reply while it is written.
With Sophon-Realtime, **＋ My voice** beside it makes a voice for replies and calls from 3 to 12
seconds of a recording: use only your own voice, or one whose owner agreed.

With **Sophon-Realtime v2 29B** loaded, a telephone button beside the message box starts a **voice call**: you talk with the
agent as on the phone, interrupt it at any time, and give it work that it does in the chat while you go on talking. The app
asks for the microphone at the first call. Use headphones if it hears itself. See [Voice calls](voice_calls.md).

**How does the source catalog differ from the release?** On `main`, [Muse-Glimmer 1.5 30B](models/muse-glimmer.md) has its own 32 GB entry. Download just the weights for text, add the projector for images and video, and optionally install the DFlash 2 drafter. Experimental [Sophon-Realtime 4B Flash](models/sophon-realtime.md), which hears and speaks Chinese and English, is in the 24 GB tier, its larger successor [Sophon-Realtime v2 29B](models/sophon-realtime-v2.md) (experimental too), which also reads pictures, in the 48 GB tier, and experimental [DeepSeek V4.1 Flash 1214](models/deepseek41.md) in the 512 GB tier. These entries came after the `v2026.12.09` installers linked above.

Interrupted model downloads retain partial files. Return to **Models** and choose
**Resume** or **Retry**. The app verifies downloaded model files before use; you
do not need to download GGUFs manually for the built-in catalog.

## 4. Use attachments, skills and generated files

**Ask about a file or picture.** Select **+ → File** or **Photo**, choose an item,
wait for the upload to finish, then ask a specific question. For an image, the
loaded model must list images among its inputs and have its vision file installed.
If the card says **Text ready · vision file not downloaded**, choose **Add vision**
or **Enable vision**, finish that download, then choose **Use** again. Audio and
video input support also depends on the model and platform; check its card.

**Find earlier work.** Use **☰ → Chats** to reopen a saved conversation. Finished
answers and artifact links are saved automatically. Open a generated file's link
to view or save it outside the app. Save documents, pictures and videos you want
to keep; artifact files live in the app's cache, which may be reclaimed.

**Dictate a message.** On Mac, hold the composer to switch to **Hold to talk** and
grant microphone/speech permission when requested. Apple dictation requests
on-device recognition where supported; otherwise Apple's recognizer may process
audio off the device. On Windows, use the operating system's voice typing
(**Windows+H**) in the message box.

**Use skills.** Open **☰ → Skills** and keep **Use skills** on for document or code
work. You can inspect a skill and enable **Use in this chat**; turning the master
switch off gives you plain chat without the skills roster. A request such as
`Create a short Word document with a packing checklist and give me the file`
needs code execution and the required tools described below.

The desktop source bundle now contains 17 packs. Recent additions include
`find-skills`, `grill-me`, `grill-with-docs`, `tdd` and `handoff`. The longer
interview/document, TDD and handoff workflows need sufficient model capacity
and context; their tested profile is Gemma 4 E4B, 16K context and 24 tool rounds.
See the [skill audit](agent_skills.md#audited-skillssh-bundle) for actual coverage.

**Find and install a skill.** Enable **Settings → Sandbox → Allow network access**,
keep skills enabled, and ask for the task. When no installed skill covers it, the
model can search skills.sh and install a found skill pinned to one commit, then use
it in the same turn, without Node.js, npm or Git and without you asking for the
installation separately (the network switch turns this off). The turn shows
`Installed <package> from <url> @ <commit>`, and the Skills sheet shows where each
hub skill came from. A search lists the installed skills that fit first (the
built-in `research` for a web lookup), and a hub skill whose name an installed skill
already has is not installed beside it unless you ask for that package by name. With
**Run code** on, the built-in research skill's web search and page reading are offered to
the model as `web_search` and `web_fetch`, which run its script in the sandbox.
An explicit empty skill selection disables discovery.
Installing runs nothing: scripts run through `skills_run` under Run code, which
installs a script's PEP 723 dependencies first; credentials and other programs a
workflow needs are still yours to provide. The Skills sheet also accepts ZIP files and
ZIP/list URLs. [Discovery details and validation limits](agent_skills.md#discover-and-install-community-skills)
include the sampled model-output failures; installation alone is not a task pass.

**Let it use your Mac.** Open **☰ → MCP servers** and switch on **Computer**. The model can then use
the programs on your Mac: read their windows, click, type and take screenshots. macOS asks for a
permission first, and the row says where to give it. The model works with your rights and shares the
pointer and the keyboard with you, so stay near while it works. Read
[Using the computer](computer_use.md) before you turn it on. It is off by default and not available
on Windows; the packages up to v2026.12.09 do not have it.

**Make or edit an image.** On a machine with the required memory, download and
**Use Qwen-Image 2.1**. Describe the picture in the composer, or attach a photo and
describe the change. Select a region with the image editor when you want a masked
edit. Finished edits offer **Compare original** and **Edit again**. A follow-up such
as "make it brighter" changes the picture above, while a new description draws a new
picture; each picture says which, and the newest offers the other reading. Optional
**LoRA plug-ins** are under the model-name menu and have separate downloads.
**Qwen-Image 2.1 Turbo** does the same in 8 steps instead of 40, about a fifth of the
time, and shares the text encoder, VAE and vision files with Qwen-Image 2.1, so having
both downloads them once; it offers only the style plug-ins validated on it.

**Make a video.** Download and **Use MiniMax-H3**, then describe a short clip or
attach a starting photo. In chat, attach a video to continue from its exact last frame;
in Video Studio, choose a video's last frame as the next take's start. Reference photos
and recordings use MiniMax-H3 reference mode, which can switch without reloading the model.
**LTX 2.5 Distilled** adds text/image-to-video with 48 kHz stereo
audio and image keyframes. It is experimental and needs the 48 GB system RAM tier.
Its five ungated base files total 43.08 GB; the optional gated Ingredients IC-LoRA
adds 1.31 GB and requires approved Hugging Face access. Its default is a short 17-frame preview; with image guides attached,
the composer offers longer clips and per-image frame position/strength. Timeline
keyframes work with the catalog entry; identity references require a separate
IC-LoRA checkpoint. Read the [LTX 2.5 guide](models/ltx-2.5.md) for setup and
measured quality limits. These are large desktop-memory workloads. Mac media generation
has recorded app measurements; Windows image/audio/video generation has not been
verified. See the [model and validation details](../TensorAgent/README.md#what-has-not-been-verified).

## 5. Build and use a knowledge library

1. Open **☰ → Knowledge**, enter a collection name and choose **Create**.
2. Choose **Upload files** or **Upload folder**. Nested folders retain their
   relative paths. **Add chats** imports selected saved conversations together
   with available attachments and generated files; this is a snapshot, so import
   again to refresh it after the chat changes.
3. Inspect extraction status and warnings, then search the collection to check
   its excerpts. `Ready`, `Partial` and `MetadataOnly` describe what was
   indexed; a retained original does not mean all its content was understood.
4. Choose **Use in this chat**. Selected collections appear above the composer;
   uploading alone does not select them. A new chat starts with no selection,
   while reopening a saved chat restores its selection.
5. Ask a question. Relevant excerpts are retrieved automatically. Models with
   tool support can search further, read surrounding context and open complete
   originals for computations when code tools are enabled. Answer source links
   and **Retrieved sources** open the cited preview and original.

Text, code, CSV/TSV, JSON, HTML, subtitles and partial Office extraction work
without a chat model during import. PDFs retain selectable text and use local
OCR for scanned or image-bearing pages: Apple Vision on supported Macs, and
automatically prepared Poppler/Tesseract on Windows. The initial portable OCR
setup needs internet; later recognition runs locally. Images and sampled video frames need a compatible loaded vision model. Audio
can use a loaded audio tower or a configured `TS_JEV_TRANSCRIPTION_URL` companion.
After enabling the capability, **Reindex** an existing metadata-only source to
derive content from its retained original.

Retrieval defaults to local BM25 search. Optional GGUF embeddings add semantic
retrieval. Check a citation against the original when accuracy matters: extraction
and generated answers can omit or misread details. Collection IDs restrict the
sources available to a request; subagents inherit the same selection.
See the [knowledge guide](knowledge-system.md) for formats, previews, quotas,
OCR setup, embedding configuration and API examples.

## 6. Configure optional code tools

Local chat and inference work without Python or Node. Desktop skills run programs
installed on your computer; the desktop packages do **not** bundle Python, Node,
npm or a browser. Install only what the task needs, using the official
[Python](https://www.python.org/downloads/) and [Node.js](https://nodejs.org/en/download)
installers. Make the programs available on `PATH`, then restart TensorAgent. The
Mac app imports your login shell's `PATH`; Windows uses the process environment.
Python-based document skills may also need packages such as `python-docx`,
`python-pptx` or `openpyxl`. A skill's instructions and any missing-tool error tell
you what is required; not every bundled skill is ready just from installing the app.

Open **☰ → Settings → Sandbox**:

| Setting | What it does |
|---|---|
| **Run code** | Allows shell commands and skill scripts. On by default; turn it off for chat without program execution. |
| **Run without a sandbox** (Windows) | Required for Windows program execution, off by default. Programs can access files and network resources available to your Windows account. Enable it only if you accept that access. |
| **Allow network access** | Allows native skill discovery/downloads and network access for code tools, off by default. Enable for research or package downloads when needed. It does not control model downloads. Windows unconfined programs have no enforced file or socket boundary. |
| **Sub-agents** | Lets the model delegate parts of a request to helper conversations on the same model. On by default; turn it off to reduce concurrent work and memory use. |

On macOS, TensorSharp confines child processes with its Seatbelt profile: they
write within the chat's workspace and allowed temporary folders. Windows has no
equivalent confinement in this app. You can leave Windows **Run without a sandbox**
off and still chat, use supported attachments, and run local model inference.
Settings shows **Now:** with the detected execution environment, including missing
Python/Node tools. Network and execution settings apply to subsequent commands;
sub-agent changes apply to the next message.

To try document work, install its tools, choose a text model with tool support,
enable the relevant skill and permissions, and ask for a small output first.
Watch the activity above the composer, then open the resulting file link. For
browser tasks, follow the separate [Playwright guide](playwright_agent.md).

## Storage and backups

The installed program and your personal data live in different locations:

| Content | macOS | Windows |
|---|---|---|
| Settings, saved conversations, installed skills | `~/Library/Application Support/TensorAgent` | `%LOCALAPPDATA%\TensorAgent\Data` |
| Knowledge originals and indexes | `~/Library/Application Support/TensorAgent/knowledge` | `%LOCALAPPDATA%\TensorAgent\Data\knowledge` |
| Default models, LoRAs, uploads, workspaces, artifacts and logs | `~/Library/Caches/TensorAgent` | `%LOCALAPPDATA%\TensorAgent\Cache` |
| Warning/error log | `~/Library/Caches/TensorAgent/logs/errors.log` | `%LOCALAPPDATA%\TensorAgent\Cache\logs\errors.log` |

Use **Settings → Storage** to see the effective model folder and counts. To move
models, wait for downloads/imports to finish, close the app, copy the existing
`<catalog-id>` subfolders into the new folder, reopen the app and save that full
folder path. The app does not move them for you. Use **Use default folder** to
restore the default location. LoRAs and other caches remain in their normal cache
folder.

For a backup, close TensorAgent and copy its data folder plus any generated files
you want to retain. Back up the cache as well if you need the uploaded files and
artifact links in saved chats to keep working. A configured model folder is
separate and needs its own copy if you want to avoid downloading weights again.
**Models → Delete** removes a model; **Settings → Delete all chats** removes saved
conversations and their associated work. Imported knowledge originals remain in
the separate data directory; remove sources in **Knowledge** to delete them.
Deletion cannot be undone.

## Update or uninstall

There is no in-app updater. Download the next release's matching package and
close TensorAgent before updating. On Mac, replace the app in Applications or run
the new PKG. On Windows, run the newer MSI; CPU and CUDA installers update the
same app installation. For ZIP deployments, extract into a fresh folder and use
that whole folder to avoid mixing versions. Only run one instance at a time.

Replacing the application does not delete its separate data and model folders.
Back them up before an update; new catalogs may retire old model entries and
reclaim their downloads. Read the release notes for compatibility changes.

To uninstall, move **TensorAgent.app** to Trash on Mac, use **Settings → Apps →
Installed apps → TensorAgent → Uninstall** on Windows (or **Apps & features** on
Windows 10), or delete a ZIP deployment's folder. Personal data and caches are
retained. To remove them too, close the app and delete the TensorAgent folders
listed above and any custom model folder only after saving what you need.

## Troubleshooting

| Problem | What to try |
|---|---|
| No `tensoragent-desktop-` files in Assets | This release has no Desktop package. Check other releases or successful packaging runs, or build from source until a packaged release is available. |
| App will not open on Mac | Confirm Apple Silicon and macOS 14+, check the checksum, and follow Apple's trusted-app procedure above. A source build's OS floor may differ from the release package. |
| Blank Windows chat window | Install/update WebView2 Evergreen Runtime, reopen the app, and confirm you extracted or installed all files. |
| Windows app closes as soon as a model loads; Event Viewer shows exception `0xc000001d` | The CPU lacks an instruction the package was compiled for. Many packages up to v2026.12.09 need AVX-512 ([issue #491](https://github.com/zhongkaifu/TensorSharp/issues/491)): install a later release. Later packages need AVX2. |
| CUDA package fails to start or load a model | Check the NVIDIA driver and GPU compatibility. Try the CPU package to separate a GPU problem from an application problem. Do not mix files from the two variants. |
| Model says **Too big** | Its physical RAM tier exceeds this computer's RAM. Disk space or a larger page file does not change catalog eligibility. Pick an eligible model. |
| Download stops or verification fails | Check connectivity, writable folder and free space; use **Resume/Retry**. If it keeps failing, delete that model from Models and download again. |
| An attached picture cannot be read | Check image input support, add the vision file and choose **Use** again. Wait for all uploads before sending. |
| Commands or document skills do not run | Check **Run code**, Windows **Run without a sandbox**, required Python/Node/packages and the **Now:** line; restart after installing tools. |
| The model says that macOS does not let TensorAgent use other programs | Open **☰ → MCP servers**: the **Computer** row says what to allow in System Settings and where. It works as soon as that is done; for screenshots, macOS may want TensorAgent opened again. |
| A research or package task cannot reach the internet | Check **Allow network access** and any system/organization restrictions. Model download access is separate. |
| Replies are slow or run out of memory | Close other large apps, select a smaller model, try a new chat and disable Sub-agents. CPU inference and first-load warm-up can be slow. KV cache precision changes require a model reload and are not supported by every model. |

For an unresolved failure, open a [GitHub issue](https://github.com/zhongkaifu/TensorSharp/issues)
with the release version, package variant, OS, RAM/GPU, selected model, exact error
and relevant lines from `errors.log`. Review logs before sharing: they may contain
your prompt, filenames or tool output. Missing models/devices and the known media
gaps are not passing validation; the existing [coverage notes](../TensorAgent/README.md#what-has-not-been-verified)
describe what has actually been exercised.
