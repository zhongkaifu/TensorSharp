"""Engine adapters for media_eval.py: how each engine is started for a case, and how its log is read.

An ARM is one way of running one engine: {"kind": "tensorsharp" | "sdcpp" | "comfyui", ...} in the machine file. An
adapter turns (arm, model set files, case, seed, output path) into a job for runner.py and turns the finished job's log
into stage timings and placement lines. Nothing here measures: runner.py does.

Stage names every adapter reports (seconds; absent when the engine does not print it):
  load          reading/uploading weights, as far as the engine reports it
  text          text (prompt) encode             vision      reference pictures through the vision tower
  vae_encode    reference/keyframe VAE encode     denoise     the whole sampling loop
  steps         [seconds per step]                decode      VAE decode (video: frames)
  audio_decode  audio VAE decode                  engine_total the engine's own total for the request
"""
import math
import os
import re
import struct
import subprocess

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text):
    return ANSI.sub("", text).replace("\r", "\n")


def git_revision(path):
    def run(*args):
        try:
            # GIT_OPTIONAL_LOCKS=0: `git status` must not rewrite the index of a tree it only describes.
            return subprocess.run(["git", "-C", path] + list(args), capture_output=True, text=True, timeout=20,
                                  env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"path": path, "commit": run("rev-parse", "HEAD"), "describe": run("describe", "--tags", "--always"),
            "dirty_files": len((run("status", "--porcelain") or "").splitlines())}


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def qwen21_sigmas(steps, image_tokens):
    """Qwen-Image-2.1's published scheduler as TensorSharp samples it (DiffusionSchedules.DynamicShift): exponential
    dynamic shift between the 256/0.5 and 8192/0.9 anchors, terminal stretch to 0.02, a final step to 0; F32 values.
    Passed to engines that take explicit sigmas so every engine denoises the same schedule."""
    if steps == 1:
        return [1.0, 0.0]
    exp_mu = math.exp(0.5 + (image_tokens - 256) * (0.9 - 0.5) / (8192 - 256))
    last = exp_mu / (exp_mu + steps - 1)
    terminal_scale = (1 - last) / (1 - 0.02)
    result = []
    for index in range(steps):
        t = (steps - index) / steps
        shifted = exp_mu / (exp_mu + (1 / t - 1))
        result.append(f32(1 - (1 - shifted) / terminal_scale))
    result[-1] = f32(0.02)
    return result + [0.0]


def h3_video_sigmas(steps, shift=12.0):
    """MiniMax-H3's base video schedule as both engines sample it (eng/validation/minimax-h3-generation.py): timesteps
    999..0 mapped through the flow shift (12 for video; the engines derive the audio stream's shift of 3 themselves)."""
    result = []
    for index in range(steps):
        timestep = 999.0 if steps == 1 else 999.0 - index * (999.0 / (steps - 1))
        t = (timestep + 1.0) / 1000.0
        result.append(f32(shift * t / (1.0 + (shift - 1.0) * t)))
    return result + [0.0]


def seconds(value, unit):
    return float(value) / 1000.0 if unit == "ms" else float(value)


def steady(steps):
    """Median of the steps after the first (the first also compiles, uploads and stores caches)."""
    later = sorted(steps[1:])
    if not later:
        return None
    mid = len(later) // 2
    return later[mid] if len(later) % 2 else (later[mid - 1] + later[mid]) / 2


# ---------------------------------------------------------------------------------------------------------------
# TensorSharp (CLI: one request a process; Server.Host: sessions)
# ---------------------------------------------------------------------------------------------------------------
class TensorSharp:
    kind = "tensorsharp"
    # Initial noise each family draws, by class: two engines with the same class and seed start from the same latent.
    noise = {"qwen-image": "philox-cuda", "h3-image": "torch-cpu", "h3-video": "philox-cuda"}

    def __init__(self, arm):
        self.arm = arm
        self.root = os.path.expanduser(arm["root"])
        self.backend = arm["backend"]
        self.dotnet = arm.get("dotnet", "dotnet")

    def identity(self):
        cli = os.path.join(self.root, "TensorSharp.Cli", "bin")
        info = {"engine": "TensorSharp", "backend": self.backend, "source": git_revision(self.root),
                "ggml": git_revision(os.path.join(self.root, "ExternalProjects", "ggml")), "binaries": {}}
        for name in ("TensorSharp.Cli.dll", "TensorSharp.Models.dll", "libGgmlOps.dylib", "libGgmlOps.so"):
            path = os.path.join(cli, name)
            if os.path.isfile(path):
                stat = os.stat(path)
                info["binaries"][name] = {"bytes": stat.st_size, "mtime": int(stat.st_mtime)}
        info["extra_args"] = self.arm.get("args", [])
        info["env"] = self.arm.get("env", {})
        return info

    def supports(self, case):
        return None     # refusals are results: the run records TensorSharp's own message

    def _model_args(self, family, files, variant):
        if family == "qwen-image":
            args = ["--model", files["dit"], "--qwen-image-vae", files["vae"], "--qwen-image-vl", files["llm"],
                    "--qwen-image-mmproj", files["mmproj"], "--qwen-image-variant", variant]
        elif family == "h3-image":
            args = ["--model", files["dit"], "--video-text-encoder", files["llm"], "--video-vae", files["vae"]]
        elif family == "h3-video":
            args = ["--model", files["dit"], "--video-text-encoder", files["llm"], "--video-vae", files["vae"]]
            if "audio_vae" in files:
                args += ["--audio-vae", files["audio_vae"]]
        else:
            raise ValueError(f"TensorSharp adapter: unknown family {family}")
        return args + ["--backend", self.backend]

    def cli_job(self, family, variant, files, case, seed, output):
        args = [self.dotnet, os.path.join(self.root, "TensorSharp.Cli", "bin", "TensorSharp.Cli.dll")]
        args += self._model_args(family, files, variant)
        args += ["--prompt", case["prompt"], "--width", str(case["width"]), "--height", str(case["height"]),
                 "--diffusion-seed", str(seed), "--output", output]
        if case.get("steps"):
            args += ["--diffusion-steps", str(case["steps"])]
        if family != "h3-image":           # H3-Image's guidance is fixed at 1 and the flag is refused above it
            args += ["--cfg", str(case.get("cfg", 1))]
        if family == "h3-video":
            args += ["--video-frames", str(case["frames"])]
            if case.get("video_mode"):
                args += ["--video-mode", case["video_mode"]]
            for key, flag in (("first_frame", "--image"), ("last_frame", "--end-image")):
                if case.get(key):
                    args += [flag, case[key]]
        for image in case.get("images", []):
            args += ["--image", image]
        if case.get("mask"):
            args += ["--mask", case["mask"]]
            if case.get("mask_crop"):
                args += ["--mask-crop"]
                if case.get("mask_crop_padding") is not None:
                    args += ["--mask-crop-padding", str(case["mask_crop_padding"])]
            if case.get("mask_feather"):
                args += ["--mask-feather", str(case["mask_feather"])]
        extra = (case.get("engine") or {}).get("tensorsharp") or {}
        args += self.arm.get("args", []) + extra.get("args", [])
        # The CLI logs beside the job, never into the tree it runs from (its default is <bin>/logs).
        env = {"TENSORSHARP_GGML_NO_UPDATE": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
               "TENSORSHARP_LOG_DIR": os.path.join(os.path.dirname(output), "ts-logs")}
        env.update(self.arm.get("env", {}))
        env.update(extra.get("env", {}))
        return {"command": args, "env": env, "cwd": self.root}

    def server_job(self, family, variant, files, port, session_dir):
        args = [self.dotnet, os.path.join(self.root, "TensorSharp.Server.Host", "bin", "TensorSharp.Server.Host.dll")]
        args += self._model_args(family, files, variant) + ["--host", "127.0.0.1", "--port", str(port)]
        args += self.arm.get("args", []) + self.arm.get("server_args", [])
        env = {"TENSORSHARP_GGML_NO_UPDATE": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
               # A second host from one bin directory needs its own Studio directory, and the benchmark its own HOME-free
               # state: nothing of the user's own server (uploads, saved MCP servers) may be read or written.
               "TS_STUDIO_DIRECTORY": os.path.join(session_dir, "studio"),
               "TENSORSHARP_LOG_DIR": os.path.join(session_dir, "ts-logs"),
               "TENSORSHARP_PREFIX_CACHE_DIR": os.path.join(session_dir, "prefix-cache")}
        env.update(self.arm.get("env", {}))
        return {"command": args, "env": env, "cwd": session_dir, "base_url": f"http://127.0.0.1:{port}",
                "ready_url": f"http://127.0.0.1:{port}/health"}

    def server_request(self, base_url, family, variant, case, seed, output, index):
        """One request of a session, in runner.py's request shape."""
        body = {"prompt": case["prompt"], "width": case["width"], "height": case["height"], "seed": seed}
        if case.get("steps"):
            body["steps"] = case["steps"]
        if family == "qwen-image":
            body["cfg"] = case.get("cfg", 1)
        if family == "h3-video":
            body.update(frames=case["frames"])
            return {"id": index, "method": "POST", "url": base_url + "/api/video-generate", "json": body, "save": output,
                    "save_from": {"kind": "json_url", "path": ["url"]}}
        if case.get("images"):
            fields = [(k, v) for k, v in body.items()]
            files = [{"name": "image", "path": p} for p in case["images"]]
            if case.get("mask"):
                files.append({"name": "mask", "path": case["mask"]})
                if case.get("mask_crop"):
                    fields.append(("maskCrop", "true"))
            return {"id": index, "method": "POST", "url": base_url + "/api/image-edit",
                    "multipart": {"fields": fields, "files": files}, "save": output,
                    "save_from": {"kind": "json_url", "path": ["url"]}}
        return {"id": index, "method": "POST", "url": base_url + "/api/image-generate", "json": body, "save": output,
                "save_from": {"kind": "json_url", "path": ["url"]}}

    _STEP = re.compile(r"\[diffusion\] (\S+) step (\d+)/(\d+) sigma [^\n]*? ([0-9.]+)s[ \t]*$", re.M)
    _IMAGE = re.compile(r"\[diffusion\] \S+ (\d+)x(\d+), (\d+) conditioning rows, (\d+) reference\(s\): ([^\n]*)")
    _VIDEO = re.compile(r"\[diffusion\] \S+ [^\n]*?(\d+) conditioning rows: (condition [^\n]*)")
    _PLACEMENT = re.compile(
        r"^(?:\[diffusion-residency\][^\n]*|Backend: [^\n]*|Native: [^\n]*|[^\n]*prefix KV cache[^\n]*|"
        r"\s*Quantized: [^\n]*|[^\n]*recommendedMaxWorkingSetSize[^\n]*|[^\n]*(?:released|releasing|declined|refus|fallback|"
        r"falls back|not supported|unsupported|WARNING)[^\n]*|[^\n]*\[(?:mlx|metal|cuda|vulkan)[^\]\n]*\][^\n]*(?:memory|limit|wired|budget)[^\n]*)$",
        re.M | re.I)
    _ERROR = re.compile(r"^[^\n]*(?:Unhandled exception|GGML_ASSERT|\bfail: |\bcrit: |error:|Error:|is NaN|non-finite|refused|"
                        r"not supported|exitCode=[1-9])[^\n]*$", re.M)

    def parse(self, text, case=None):
        text = clean(text)
        stages, steps = {}, []
        for _, index, total, value in self._STEP.findall(text):
            steps.append(float(value))
        match = re.search(r"Loaded model[^\n]*elapsedMs=([0-9.]+)", text)
        if match:
            stages["load"] = float(match.group(1)) / 1000
        image = self._IMAGE.search(text)
        video = self._VIDEO.search(text)
        if image:
            stages["conditioning_rows"] = int(image.group(3))
            for name, key in (("text", "text"), ("vision", "vision"), ("VAE encode", "vae_encode"), ("denoise", "denoise"),
                              ("decode", "decode"), ("total", "engine_total")):
                m = re.search(r"(?:^|, )" + re.escape(name) + r" ([0-9.]+)s", image.group(5))
                if m:
                    stages[key] = float(m.group(1))
        elif video:
            stages["conditioning_rows"] = int(video.group(1))
            for name, key in (("condition", "text"), ("denoiser", "denoiser_load"), ("encode", "vae_encode"),
                              ("denoise", "denoise"), ("decode", "decode"), ("audio", "audio_decode"),
                              ("total", "engine_total")):
                m = re.search(r"(?:^|, )" + re.escape(name) + r" ([0-9.]+)s", video.group(2))
                if m:
                    stages[key] = float(m.group(1))
        if steps:
            stages["steps"] = steps
        placement = [line.strip() for line in self._PLACEMENT.findall(text)][:60]
        errors = [line.strip()[:400] for line in self._ERROR.findall(text)][:20]
        return {"stages": stages, "placement": placement, "errors": errors, "complete": bool(image or video)}

    def split_requests(self, text):
        """A server log's per-request stage records, in order (one summary line per finished request)."""
        text = clean(text)
        marks = [m.end() for m in re.finditer(r"\[diffusion\] \S+ [^\n]*total [0-9.]+s", text)]
        pieces, start = [], 0
        for end in marks:
            pieces.append(self.parse(text[start:end]))
            start = end
        return pieces


# ---------------------------------------------------------------------------------------------------------------
# stable-diffusion.cpp (sd-cli; sd-server for sessions)
# ---------------------------------------------------------------------------------------------------------------
class SdCpp:
    kind = "sdcpp"
    noise = {"qwen-image": "philox-cuda", "h3-image": "torch-cpu", "h3-video": "philox-cuda"}

    def __init__(self, arm):
        self.arm = arm
        self.root = os.path.expanduser(arm["root"])
        self.bin = os.path.join(self.root, arm.get("bin", "build/bin"))
        self.backend = arm.get("backend")

    def identity(self):
        info = {"engine": "stable-diffusion.cpp", "backend": self.backend or "default", "source": git_revision(self.root),
                "ggml": git_revision(os.path.join(self.root, "ggml")), "build": self.arm.get("build"), "binaries": {}}
        for name in ("sd-cli", "sd-server"):
            path = os.path.join(self.bin, name)
            if os.path.isfile(path):
                stat = os.stat(path)
                info["binaries"][name] = {"bytes": stat.st_size, "mtime": int(stat.st_mtime)}
        info["extra_args"] = self.arm.get("args", [])
        return info

    def supports(self, case):
        if case.get("mask"):
            return ("stable-diffusion.cpp's CLI has no masked reference edit for this family "
                    "(its --mask belongs to --init-img inpainting; a region edit needs a DGL program)")
        return None

    def _sampling(self, family, variant, case, seed):
        rng = "cuda" if self.noise[family] == "philox-cuda" else "cpu"
        args = ["--cfg-scale", str(case.get("cfg", 1)), "--sampling-method", "euler", "--rng", rng, "--seed", str(seed)]
        if family == "qwen-image":
            if variant == "turbo":
                args += ["--steps", "8", "--sigmas", "qwen-image-2.1-turbo"]
            else:
                steps = case.get("steps") or 40
                sigmas = qwen21_sigmas(steps, (case["width"] // 16) * (case["height"] // 16))
                args += ["--steps", str(steps), "--sigmas", ",".join(format(v, ".9g") for v in sigmas)]
        elif family == "h3-image":
            args += ["--steps", str(case.get("steps") or 6), "--sigmas", "minimax-h3-image"]
        elif family == "h3-video":
            steps, shift = case.get("steps") or 20, case.get("flow_shift", 12)
            args += ["--steps", str(steps), "--flow-shift", str(shift),
                     "--sigmas", ",".join(format(v, ".9g") for v in h3_video_sigmas(steps, float(shift)))]
        return args

    def cli_job(self, family, variant, files, case, seed, output):
        args = [os.path.join(self.bin, "sd-cli")]
        if family == "h3-video":
            args += ["-M", "vid_gen"]
        args += ["--diffusion-model", files["dit"], "--vae", files["vae"], "--llm", files["llm"]]
        if family == "qwen-image" and case.get("images"):
            args += ["--llm_vision", files["mmproj"]]
        if family == "h3-video" and "audio_vae" in files:
            args += ["--audio-vae", files["audio_vae"]]
        if self.backend:
            args += ["--backend", self.backend]
        args += ["-p", case["prompt"], "-W", str(case["width"]), "-H", str(case["height"])]
        args += self._sampling(family, variant, case, seed)
        if family == "h3-video":
            args += ["--video-frames", str(case["frames"]), "--fps", str(case.get("fps", 24))]
            if case.get("first_frame"):
                args += ["-i", case["first_frame"]]
            if case.get("last_frame"):
                args += ["--end-img", case["last_frame"]]
        for image in case.get("images", []):
            args += ["-r", image]
        extra = (case.get("engine") or {}).get("sdcpp") or {}
        args += self.arm.get("args", []) + self.arm.get(f"args_{family}", []) + extra.get("args", [])
        args += ["-v", "-o", output]
        env = dict(self.arm.get("env", {}))
        env.update(extra.get("env", {}))
        return {"command": args, "env": env, "cwd": os.path.dirname(output)}

    TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
    H3_IMAGE_SIGMAS = None      # sd-server takes its preset from the command line (--sigmas minimax-h3-image)

    def server_job(self, family, variant, files, port, session_dir):
        """sd-server with the model named on its command line; a request then only carries prompt, size, seed, sigmas."""
        args = [os.path.join(self.bin, "sd-server"), "--listen-ip", "127.0.0.1", "--listen-port", str(port),
                "--output-dir", os.path.join(session_dir, "sd-output"),
                "--diffusion-model", files["dit"], "--vae", files["vae"], "--llm", files["llm"]]
        if family == "qwen-image" and "mmproj" in files:
            args += ["--llm_vision", files["mmproj"]]
        if self.backend:
            args += ["--backend", self.backend]
        args += ["--rng", "cuda" if self.noise[family] == "philox-cuda" else "cpu", "--cfg-scale", "1", "--sampling-method", "euler"]
        if family == "h3-image":
            args += ["--sigmas", "minimax-h3-image", "--steps", "6"]
        args += self.arm.get("args", []) + self.arm.get(f"args_{family}", []) + ["-v"]
        return {"command": args, "env": dict(self.arm.get("env", {})), "cwd": session_dir, "base_url": f"http://127.0.0.1:{port}",
                "ready_url": f"http://127.0.0.1:{port}/sdcpp/v1/capabilities"}

    def server_request(self, base_url, family, variant, case, seed, output, index):
        import json as _json
        extra = {}
        steps = case.get("steps")
        if family == "qwen-image":
            sigmas = self.TURBO_SIGMAS if variant == "turbo" else qwen21_sigmas(steps or 40, (case["width"] // 16) * (case["height"] // 16))
            extra = {"sample_params": {"custom_sigmas": [float(format(v, ".9g")) for v in sigmas]}}
            steps = len(sigmas) - 1
        prompt = case["prompt"] + (f"<sd_cpp_extra_args>{_json.dumps(extra)}</sd_cpp_extra_args>" if extra else "")
        body = {"prompt": prompt, "width": case["width"], "height": case["height"], "seed": seed, "cfg_scale": case.get("cfg", 1),
                "sampler_name": "Euler", "batch_size": 1}
        if steps:
            body["steps"] = steps
        if case.get("images"):
            return {"id": index, "error": "reference requests are not sent to sd-server by this adapter"}
        return {"id": index, "method": "POST", "url": base_url + "/sdapi/v1/txt2img", "json": body, "save": output,
                "save_from": {"kind": "json_b64", "path": ["images", 0]}}

    def split_requests(self, text):
        """A server log's per-request stage records, in order (each request ends with its `completed in` total)."""
        text = clean(text)
        marks = [m.end() for m in re.finditer(r"\[I\] (?:DGL execution|generate_image) completed in [0-9.]+ ?(?:ms|s)[^\n]*", text)]
        pieces, start = [], 0
        for end in marks:
            pieces.append(self.parse(text[start:end]))
            start = end
        return pieces

    _STAGE = {"encode_prompt": "text", "sample": "denoise", "vae_decode": "decode", "vae_encode": "vae_encode",
              "audio_vae_decode": "audio_decode", "DGL execution": "engine_total"}
    _DONE = re.compile(r"\[I\] ([A-Za-z_ ]+?) completed in ([0-9.]+) (ms|s)\b")
    _STEPLINE = re.compile(r"\|=*>?\s*\|\s*(\d+)/(\d+)\s+-\s+([0-9.]+)(s/it|it/s)")
    _PLACEMENT = re.compile(
        r"^[^\n]*(?:auto-fit plan|available weight/compute budget|params, compute|flash attention auto|conv[23]d direct auto|"
        r"Metal INT8|compute buffer size|weights: [0-9.]+ MiB|falling back|fallback|retry|out of memory|offload|"
        r"segmented|params backend buffers|\[W\])[^\n]*$", re.M)
    _ERROR = re.compile(r"^[^\n]*(?:\[E\]|GGML_ASSERT|Assertion|failed|Segmentation|abort)[^\n]*$", re.M)

    def parse(self, text, case=None):
        text = clean(text)
        stages = {}
        for name, value, unit in self._DONE.findall(text):
            key = self._STAGE.get(name.strip())
            if key:
                stages[key] = stages.get(key, 0.0) + seconds(value, unit)
            else:
                stages.setdefault("other", {})[name.strip()] = seconds(value, unit)
        load = [float(v) for v in re.findall(r"loading tensors completed, taking ([0-9.]+)s", text)]
        if load:
            stages["load"] = sum(load)
        # Per-step progress lines belong to the sampling section only (VAE tiling prints the same bar).
        steps = []
        for section in re.findall(r"sampling started:.*?(?=\[I\] sample completed)", text, re.S):
            seen = {}
            for index, total, value, unit in self._STEPLINE.findall(section):
                rate = float(value)
                if unit == "it/s" and rate <= 0:
                    continue
                seen[int(index)] = (1.0 / rate) if unit == "it/s" else rate
            steps += [seen[i] for i in sorted(seen)]
        if steps:
            stages["steps"] = steps
            # The bar rounds to three digits; the sampling total is exact, so the later steps' mean is derived from it.
            if "denoise" in stages and len(steps) > 1:
                stages["steady_step_from_total"] = (stages["denoise"] - steps[0]) / (len(steps) - 1)
        placement = [ANSI.sub("", line).strip()[:300] for line in self._PLACEMENT.findall(text)][:60]
        errors = [line.strip()[:400] for line in self._ERROR.findall(text)][:20]
        complete = bool(re.search(r"\d+/\d+ (?:images|videos?) saved|save result [^\n]*\(success\)|"
                                  r"\[I\] (?:DGL execution|generate_image) completed in", text))
        return {"stages": stages, "placement": placement, "errors": errors, "complete": complete}


# ---------------------------------------------------------------------------------------------------------------
# mflux (MLX): its own weight folders; prints a progress bar and no stage times, so the runner timestamps its output
# ---------------------------------------------------------------------------------------------------------------
class Mflux:
    kind = "mflux"
    noise = {"qwen-image": "mlx"}      # its own generator: never the same latent as another engine's

    def __init__(self, arm):
        self.arm = arm
        self.venv = os.path.expanduser(arm["root"])

    def identity(self):
        info = {"engine": "mflux", "backend": "mlx", "source": {"path": self.venv, "commit": None, "describe": None}, "ggml": {},
                "build": self.arm.get("build"), "extra_args": self.arm.get("args", []), "packages": {}}
        freeze = os.path.join(os.path.dirname(self.venv.rstrip("/")), "mflux-freeze.txt")
        if os.path.isfile(freeze):
            with open(freeze) as f:
                for line in f:
                    name, _, version = line.strip().partition("==")
                    if name in ("mflux", "mlx", "mlx-metal", "torch", "transformers"):
                        info["packages"][name] = version
            info["source"]["describe"] = "mflux " + info["packages"].get("mflux", "?") + ", mlx " + info["packages"].get("mlx", "?")
        return info

    def supports(self, case):
        if case.get("mask"):
            return "mflux's masked edit is its ControlNet command with other weights (not installed here)"
        if case.get("kind") in ("t2v", "i2v", "fl2v"):
            return "mflux has no MiniMax-H3 video model"
        return None

    def cli_job(self, family, variant, files, case, seed, output):
        if family != "qwen-image":
            raise ValueError("the mflux adapter runs Qwen-Image-2.1 only")
        edit = bool(case.get("images"))
        tool = "mflux-generate-qwen-2.1-edit" if edit else "mflux-generate-qwen-2.1"
        args = [os.path.join(self.venv, "bin", tool), "--model", os.path.dirname(files["dir"]),
                "--base-model", "qwen-image-2.1-turbo" if variant == "turbo" else "qwen-image-2.1",
                "--prompt", case["prompt"], "--seed", str(seed), "--width", str(case["width"]), "--height", str(case["height"]),
                "--steps", str(case.get("steps") or (8 if variant == "turbo" else 40)), "--output", output]
        if edit:
            args += ["--image-paths"] + list(case["images"])
        extra = (case.get("engine") or {}).get("mflux") or {}
        args += self.arm.get("args", []) + extra.get("args", [])
        scratch = self.arm.get("home") or os.path.join(os.path.dirname(self.venv.rstrip("/")), "home")
        env = {"HOME": scratch, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TQDM_MININTERVAL": "0"}
        env.update(self.arm.get("env", {}))
        return {"command": args, "env": env, "cwd": os.path.dirname(output), "timestamps": True}

    _BAR = re.compile(r"^\[\+([0-9.]+)\][^\n]*?\|\s*(\d+)/(\d+) \[", re.M)
    _STAMP = re.compile(r"^\[\+([0-9.]+)\] ?(.*)$", re.M)

    def parse(self, text, case=None):
        text = clean(text)
        stages = {}
        expected = (case or {}).get("steps")
        # The sampling bar is the one whose total is the request's step count; a step ends when its count first appears.
        first_seen = {}
        for stamp, index, total in self._BAR.findall(text):
            if expected and int(total) != int(expected):
                continue
            first_seen.setdefault(int(index), float(stamp))
        if first_seen and 0 in first_seen:
            ordered = [first_seen[i] for i in sorted(first_seen)]
            steps = [b - a for a, b in zip(ordered, ordered[1:])]
            if steps:
                stages["steps"] = steps
                stages["denoise"] = ordered[-1] - ordered[0]
                stages["before_denoise"] = ordered[0]          # process start to the first step: imports, weights, text encode
        stamps = [(float(t), line) for t, line in self._STAMP.findall(text)]
        if stamps and first_seen:
            end = max(first_seen.values())
            last = max(t for t, _ in stamps)
            stages["after_denoise"] = last - end                # the last step to the last output line: VAE decode, saving
        placement = [line[:300] for _, line in stamps if re.search(r"quantiz|memory|cache limit|low.ram|wired|GB|MLX|Metal|warning", line, re.I)][:40]
        errors = [line[:400] for _, line in stamps if re.search(r"Traceback|Error|error:|Exception|Killed", line)][:20]
        complete = bool(stages.get("steps")) and not any("Traceback" in e for e in errors)
        return {"stages": stages, "placement": placement, "errors": errors, "complete": complete}


ADAPTERS = {"tensorsharp": TensorSharp, "sdcpp": SdCpp, "mflux": Mflux}


def make(arm):
    kind = arm["kind"]
    if kind not in ADAPTERS:
        raise ValueError(f"unknown engine kind {kind!r} (known: {', '.join(sorted(ADAPTERS))})")
    return ADAPTERS[kind](arm)
