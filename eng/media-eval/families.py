"""Model sets of the media families: which files a run needs, where they are, and what they are.

A model set names the files of one runnable configuration (denoiser, text encoder, vision projector, VAEs). Paths are
relative to the machine's models root and follow TensorSharp's config/*.json layout (TENSORSHARP_MODELS); a file is also
looked up as <root>/<family>/<name> and <root>/<name>, and a machine file can pin any role to an absolute path
("files": {"<model set>.<role>": "/abs/path"}).

`pins` are the SHA-256 values TensorSharp's configs pin (the Hugging Face LFS oids of the named revisions); a run
records each file's bytes and SHA-256 and whether it equals its pin.
"""
import hashlib
import json
import os

# role -> (config-layout relative path, pinned sha256 or None)
MODEL_SETS = {
    # ---- Qwen-Image-2.1 (config/qwen-image-2.1.json, config/qwen-image-2.1-turbo.json) -------------------------
    "qwen-image-2.1-q4km": {
        "family": "qwen-image", "variant": "base",
        "source": "Abiray/Qwen-Image-2.1-GGUF@c9dd1210 + Comfy-Org/Qwen-Image-2.1@ace0edeb (VAE) + Qwen/Qwen3-VL-8B-Instruct-GGUF@f982a075",
        "files": {
            "dit": ("qwen-image-2.1/qwen_image_2.1_Q4_K_M.gguf", "dc956c958fbfa1d5c64ec316d7e865283d17d97a9eb332a4a74a4d63afaae9a5"),
            "vae": ("qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors", "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
            "llm": ("qwen-image-2.1/Qwen3VL-8B-Instruct-Q4_K_M.gguf", "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2"),
            "mmproj": ("qwen-image-2.1/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38"),
        },
    },
    "qwen-image-2.1-turbo-q5ks": {
        "family": "qwen-image", "variant": "turbo",
        "source": "unsloth/Qwen-Image-2.1-Turbo-GGUF@5d1f9f75 + the 2.1 companions",
        "files": {
            "dit": ("qwen-image-2.1/qwen-image-2.1-turbo-Q5_K_S.gguf", "72d93eb6f5d7be1a619c34f525393d001bc2fb9485d087f63c8462932b40177d"),
            "vae": ("qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors", "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
            "llm": ("qwen-image-2.1/Qwen3VL-8B-Instruct-Q4_K_M.gguf", "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2"),
            "mmproj": ("qwen-image-2.1/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38"),
        },
    },
    "qwen-image-2.1-turbo-q8": {
        "family": "qwen-image", "variant": "turbo",
        "source": "unsloth/Qwen-Image-2.1-Turbo-GGUF@5d1f9f75 + the 2.1 companions",
        "files": {
            "dit": ("qwen-image-2.1/qwen-image-2.1-turbo-Q8_0.gguf", "399d2ddc3636f36456e2f5bfa57187da4e38721bc046430317f42a9eab5b1712"),
            "vae": ("qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors", "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
            "llm": ("qwen-image-2.1/Qwen3VL-8B-Instruct-Q4_K_M.gguf", "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2"),
            "mmproj": ("qwen-image-2.1/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38"),
        },
    },
    # ---- MiniMax-H3-Image (config/minimax-h3-image*.json) ----------------------------------------------------
    "minimax-h3-image-q4km": {
        "family": "h3-image", "variant": "base",
        "source": "unsloth/MiniMax-H3-Image-GGUF@0d25c734 + Comfy-Org/MiniMax-H3-Image@0bb149f5 (VAE) + unsloth/MiniMax-H3-GGUF@d629413c (text encoder)",
        "files": {
            "dit": ("minimax-h3-image/minimax_h3_image_pruned-Q4_K_M.gguf", "ef784687ff25a974191d00f941388060ef971286fbd2e98b2769fa78c8d599a8"),
            "llm": ("qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc"),
            "vae": ("minimax-h3-image/minimax_h3_image_vae_fp16.safetensors", "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af"),
        },
    },
    "minimax-h3-image-q8": {
        "family": "h3-image", "variant": "base",
        "source": "unsloth/MiniMax-H3-Image-GGUF@0d25c734 + the Q4_K_M set's companions",
        "files": {
            "dit": ("minimax-h3-image/minimax_h3_image_pruned-Q8_0.gguf", None),
            "llm": ("qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc"),
            "vae": ("minimax-h3-image/minimax_h3_image_vae_fp16.safetensors", "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af"),
        },
    },
    "minimax-h3-image-bf16": {
        "family": "h3-image", "variant": "base",
        "source": "Comfy-Org/MiniMax-H3-Image@0bb149f5 + unsloth/MiniMax-H3-GGUF@d629413c (text encoder)",
        "files": {
            "dit": ("minimax-h3-image/minimax_h3_image_pruned_bf16.safetensors", "a767f5325db019588b3491a93d80288d336c826a7aeb87bec67675e554367222"),
            "llm": ("qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc"),
            "vae": ("minimax-h3-image/minimax_h3_image_vae_fp16.safetensors", "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af"),
        },
    },
    # ---- MiniMax-H3 video with audio (config/minimax-h3-fl2va.json) ------------------------------------------
    "minimax-h3-fl2va-q4k": {
        "family": "h3-video", "variant": "base",
        "source": "unsloth/MiniMax-H3-GGUF@d629413c (denoisers, text encoder) + Comfy-Org/MiniMax-H3@bf92c409 (VAEs)",
        "files": {
            "dit": ("minimax_h3_fl2va_pruned-Q4_K.gguf", "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"),
            "llm": ("qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc"),
            "vae": ("minimax_h3_video_vae_fp16.safetensors", "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
            "audio_vae": ("minimax_h3_audio_vae_fp32.safetensors", "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
        },
        "optional": {
            "ref_dit": ("minimax_h3_ref2va_pruned-Q4_K.gguf", "2fa5840021cf6967843eaeefde9aaa277e540de02986d5ee3d5b0e6a7a8c9dec"),
        },
    },
}

# ---- other engines' own weight formats (a directory: the role "dir" names one file inside it) -----------------------
MODEL_SETS["qwen-image-2.1-turbo-mflux-4bit"] = {
    "family": "qwen-image", "variant": "turbo",
    "source": "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit@972ad82377ce1190b64256d35966108c500075df (mflux MLX weights, 4-bit: "
              "transformer 4.15 GB, text encoder 5.13 GB, VAE 1.35 GB)",
    "files": {"dir": ("Qwen-Image-2.1-Turbo-mflux-4bit/model_index.json", None)},
}

# Files TensorSharp reads beside the MiniMax-H3 text encoder (its GGUF carries no tokenizer).
H3_TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json")

DEFAULT_MODEL_SET = {"qwen-image": {"base": "qwen-image-2.1-q4km", "turbo": "qwen-image-2.1-turbo-q5ks"},
                     "h3-image": {"base": "minimax-h3-image-q4km"},
                     "h3-video": {"base": "minimax-h3-fl2va-q4k"}}


def resolve(model_set, machine):
    """{role: absolute path} for the model set on this machine. Raises FileNotFoundError naming what is missing."""
    spec = MODEL_SETS[model_set]
    root = os.path.expanduser(machine.get("models", ""))
    pinned = machine.get("files", {})
    found, missing = {}, []

    def locate(role, relative):
        override = pinned.get(f"{model_set}.{role}")
        candidates = [override] if override else []
        name = os.path.basename(relative)
        candidates += [os.path.join(root, relative), os.path.join(root, spec["family"], name), os.path.join(root, name)]
        for extra in machine.get("model_dirs", []):
            candidates += [os.path.join(extra, relative), os.path.join(extra, name)]
        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                return os.path.abspath(candidate)
        return None

    for role, (relative, _) in spec["files"].items():
        path = locate(role, relative)
        if path:
            found[role] = path
        else:
            missing.append(f"{role}: {relative}")
    for role, (relative, _) in spec.get("optional", {}).items():
        path = locate(role, relative)
        if path:
            found[role] = path
    if missing:
        raise FileNotFoundError(f"model set {model_set}: not found under {root!r}: " + "; ".join(missing))
    return found


class HashCache:
    """SHA-256 of large files, computed once per (path, size, mtime) and kept in a JSON file."""

    def __init__(self, path):
        self.path = path
        try:
            with open(path) as f:
                self.entries = json.load(f)
        except (OSError, ValueError):
            self.entries = {}

    def sha256(self, file):
        stat = os.stat(file)
        key = f"{file}|{stat.st_size}|{stat.st_mtime_ns}"
        if key not in self.entries:
            digest = hashlib.sha256()
            with open(file, "rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    digest.update(chunk)
            self.entries[key] = digest.hexdigest()
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.entries, f, indent=1)
            os.replace(tmp, self.path)
        return self.entries[key]


def describe(model_set, files, hashes):
    """[{role, path, bytes, sha256, pinned, matches_pin}] for a run record."""
    spec = MODEL_SETS[model_set]
    pins = {role: pin for role, (_, pin) in {**spec["files"], **spec.get("optional", {})}.items()}
    out = []
    for role, path in sorted(files.items()):
        if role == "dir":       # a weight directory: every file of 1 MB or more in it, by relative name
            root = os.path.dirname(path)
            for folder, _, names in sorted(os.walk(root)):
                for name in sorted(names):
                    full = os.path.join(folder, name)
                    if ".cache" in full or os.path.getsize(full) < (1 << 20):
                        continue
                    out.append({"role": "dir:" + os.path.relpath(full, root), "path": full, "bytes": os.path.getsize(full),
                                "sha256": hashes.sha256(full) if hashes else None, "pinned_sha256": None, "matches_pin": None})
            continue
        digest = hashes.sha256(path) if hashes else None
        pin = pins.get(role)
        out.append({"role": role, "path": path, "bytes": os.path.getsize(path), "sha256": digest, "pinned_sha256": pin,
                    "matches_pin": (digest == pin) if (digest and pin) else None})
    return out
