# Three reference PNGs to a MiniMax H3 clip on Apple Silicon

This is the 12-node ComfyUI graph from the TensorSharp Mac recording. It starts
with three PNGs, runs Qwen-Image-2.1 Turbo to make a new seated image, then runs
MiniMax H3 Ref2VA locally. No generated image or video is needed to start.

**Before running:** use H3 only where your rights cover both deployment and the
intended use of its outputs. The [public MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
restricts use and output display in excluded territories (including the US, EU,
UK and Republic of Korea); a separate license can apply. Qwen-Image-2.1 Turbo is
under a [non-commercial research license](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE).
This folder contains the workflow, original inputs, helper code and measurements.
It does not redistribute model weights, generated outputs, or the recording.

## 1. Install and build

The recording ran on a MacBook Pro M5 Pro with 48 GB of unified memory.
Install the [Arm64 .NET 11 SDK](https://dotnet.microsoft.com/en-us/download/dotnet/11.0)
(the engine checkout requests **11.0.101**), Homebrew, and Xcode Command Line Tools
(`xcode-select --install` if `xcode-select -p` fails). Allow at least 65 GB of free
disk space for the model files, build, and outputs. Initial downloads are large:
the H3 preset alone is about 46 GB and fetches both denoisers.

Run these commands in the same shell. If following a link to a branch or commit
that is not yet on `main`, check out that branch or commit in the first clone
before defining `DEMO`. The second checkout keeps the engine at the recording's
revision without removing this example from the first checkout.

```bash
brew install cmake ffmpeg python@3.12
dotnet --list-sdks

mkdir -p "$HOME/tensorsharp-comfy-demo"
cd "$HOME/tensorsharp-comfy-demo"
WORK="$(pwd -P)"

git clone https://github.com/zhongkaifu/TensorSharp.git "$WORK/TensorSharp"
DEMO="$WORK/TensorSharp/examples/comfyui/demos/h3-ref2va-mac"
ENGINE_REV=ee566b15073989086892b080bf102c1d4e50c0ac
git -C "$WORK/TensorSharp" worktree add --detach "$WORK/TensorSharp-engine" "$ENGINE_REV"
export TENSORSHARP_REPO="$WORK/TensorSharp-engine"
export TENSORSHARP_MODELS="$WORK/models"
(
  cd "$TENSORSHARP_REPO"
  dotnet build "$TENSORSHARP_REPO/TensorSharp.Server.Host/TensorSharp.Server.Host.csproj" \
    -c Release -p:TensorSharpSkipMlxNative=true
)
test -f "$TENSORSHARP_REPO/TensorSharp.Server.Host/bin/libGgmlOps.dylib"

git clone --depth 1 --branch v0.40.0 https://github.com/Comfy-Org/ComfyUI.git "$WORK/ComfyUI"
(
  cd "$WORK/ComfyUI"
  python3.12 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
)
bash "$DEMO/install-workflow.sh" "$WORK/ComfyUI"
```

No TensorAgent, MAUI, MLX, ComfyUI Manager, or cloud inference API is needed.
The installer links the three node folders, copies the inputs, makes the two
profiles discoverable, and starts ComfyUI on loopback. Its `--cpu` flag applies
to ComfyUI orchestration; both TensorSharp profiles select `ggml_metal`.
Below, the graph uses ports 5097 and 5102 for TensorSharp. Keep them free so
ComfyUI owns both model processes. If port 8187 is busy, use
`COMFYUI_PORT=8188 bash "$DEMO/install-workflow.sh" "$WORK/ComfyUI"` and open port
8188 instead. The profiles allow up to two hours at startup for first downloads;
you can reuse compatible cached model files via an absolute `TENSORSHARP_MODELS`.

## 2. Open the graph and run once

1. Open **http://127.0.0.1:8187** in your browser. Drag
   [`end-to-end-workflow.json`](end-to-end-workflow.json) from the local example
   folder onto the canvas.
2. Check that the three **Load Image** widgets point to the listed files in
   [`inputs/`](inputs). The [full-body artwork](../../../../imgs/assistant_logo_2.png)
   and [face close-up](../../../../imgs/assistant_logo.png) are exact copies of
   existing TensorSharp assets. The third PNG is the separate wardrobe input from
   the recording, not the output of either stage in this graph. All three input
   hashes are in [`measured-results.json`](measured-results.json).
3. Click **Run** once. In separate terminals, watch
   `$HOME/tensorsharp-comfy-demo/ComfyUI/logs/tensorsharp-5097.log` and, after the
   video node starts, `tensorsharp-5102.log` in the same directory.
4. Click **Play** in **TensorSharp Video** when the queue completes. A fresh run
   writes `TSV6_Seated_First_Frame_00001_.png` and
   `TSV6_H3_Ref2VA_Motion_00001_.mp4` under `ComfyUI/output/`; repeated runs may
   write a different counter.

You can substitute your own PNGs while keeping the reference roles and order.
Keep the first image a full-body pose, the second a close-up of the same
character, and the third a wardrobe reference.

## 3. What the graph does

- **Image:** the preparation helper proportionally fits the three sources on
  576 × 704 RGB cards, using their alpha to composite onto a matte. The official
  TensorSharp Image node receives the character, face, and wardrobe batch. It
  generates the seated image using Qwen-Image-2.1 Turbo Q5_K_S at **576 × 704,
  8 steps, CFG 1, seed 28805**. Save Image writes the PNG; the video stage
  consumes the generated tensor directly.
- **Handoff:** TensorSharp Stop Server releases Qwen while passing the image
  through. Image From Batch selects index **1** (the original face), and Batch
  Images puts the generated still first and the original face second. The
  deferred-server helper returns a server descriptor after the stopped image
  branch reaches it, so H3 doesn't start while Qwen still holds unified memory.
- **Video:** TensorSharp Video receives the two images through
  `reference_images`. Mode `ref` selects **Ref2VA Q4_K** at **512 × 640,
  90 frames, 24 fps, 20 steps, CFG 1, seed 38702**, with audio off. The server
  preset filename contains `fl2va` because it bundles both denoisers. No
  FL2VA-only Turbo LoRA is loaded. Neither `first_frame` nor `last_frame` is wired.
  Ref2VA conditions the opening composition and face; it does not pixel-lock
  the first frame or enforce exact identity in every frame.

The prompts and all sampling settings are stored in the workflow. The pinned
engine presets are
[Qwen Turbo](https://github.com/zhongkaifu/TensorSharp/blob/ee566b15073989086892b080bf102c1d4e50c0ac/config/qwen-image-2.1-turbo.json)
and
[H3](https://github.com/zhongkaifu/TensorSharp/blob/ee566b15073989086892b080bf102c1d4e50c0ac/config/minimax-h3-fl2va.json).

## Results from the recording

The graph took **16 min 14 s** with weights already on disk: about **52 s** for
image generation and handoff and **15 min 21 s** for the H3 stage. The wait is
sped up in the recording, but the **3.75 s** preview plays at normal speed.
The stand and two-handed heart were clear; the turn was smaller than requested,
and the shoes left the frame after standing. Different inputs or builds may
produce different pixels even with fixed seeds.

```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_frames \
  -of default=noprint_wrappers=1 \
  "$HOME/tensorsharp-comfy-demo/ComfyUI/output/TSV6_H3_Ref2VA_Motion_00001_.mp4"
```
