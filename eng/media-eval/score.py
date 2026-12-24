#!/usr/bin/env python3
"""score.py: program-computed quality of the outputs media_eval.py recorded. Runs in the metrics venv (setup-metrics.sh).

    <venv>/bin/python score.py --runs <out>/runs/mac-qwen-image.jsonl --out <out>/scores/mac-qwen-image.jsonl

For every (cell, arm) with a finished output it scores the first measured output (and notes whether every repetition
wrote the same bytes), and for every pair of arms on one cell it compares the two outputs.

Per output
  clip           100 x cosine(CLIP image embedding, CLIP text embedding of the case's `clip_text`, else its prompt)
  ocr_exact      share of the case's `ocr` strings found exactly in the recognized text (after normalization)
  ocr_similarity mean over those strings of 1 - (edit distance to the best-matching part of the recognized text) / length
  edits          clip_directional (cosine of the image change and the text change, source -> result), source_psnr_outside
                 (PSNR against the source outside the case's keep box or mask), mask: preserved_exact / max |difference|
                 outside the selection, mean |difference| inside it
  video          clip per sampled frame (mean, min), temporal_lpips (mean LPIPS of consecutive frames), warp_error (mean
                 |frame(t) - frame(t+1) warped by Farneback flow|, 0..255), audio stream: seconds, rate, channels, peak, rms
Per pair of arms (same case, size and seed)
  psnr (8-bit RGB), ssim (luma, skimage, Gaussian weights), lpips (AlexNet v0.1); `same_noise` says whether the two
  engines started from the same initial latent (then the numbers measure the implementations; otherwise they only
  measure that two different pictures were drawn). Videos: per-frame mean/min PSNR and mean SSIM, audio cosine.

Checkpoints (recorded with their SHA-256 in the first output line, type "meta"):
  CLIP   open_clip `ViT-L-14-quickgelu` / pretrained `openai` = OpenAI CLIP ViT-L/14 (text is truncated at 77 tokens:
         flagged `clip_text_truncated`)
  OCR    RapidOCR PP-OCRv6 detection + recognition (`--ocr-model medium`, or the bundled `small`), ONNX Runtime, CPU
  LPIPS  lpips 0.1 `alex` (torchvision AlexNet features + the package's linear layers)
Everything runs on the CPU by default so a score does not depend on the machine's GPU.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import wave

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textmatch import ocr_scores  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SCORE_VERSION = 3


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path, size=None):
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "P"):       # composite transparency over white, as a viewer shows it
            rgba = im.convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white, rgba)
        im = im.convert("RGB")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return None if mse == 0 else 10 * math.log10(255.0 * 255.0 / mse)     # None = identical


def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(luma(a.astype(np.float64)), luma(b.astype(np.float64)), data_range=255.0,
                                       gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


# ---------------------------------------------------------------------------------------------------------------
# Metric models
# ---------------------------------------------------------------------------------------------------------------
class Models:
    def __init__(self, checkpoints, device, ocr_model):
        self.checkpoints, self.device, self.ocr_model = checkpoints, device, ocr_model
        self.threads = 0
        os.makedirs(checkpoints, exist_ok=True)
        os.environ.setdefault("TORCH_HOME", os.path.join(checkpoints, "torch"))
        os.environ.setdefault("HF_HOME", os.path.join(checkpoints, "hf"))
        self._clip = self._lpips = self._ocr = None
        self.meta = {"clip": None, "lpips": None, "ocr": None}

    def clip(self):
        if self._clip is None:
            import open_clip
            import torch
            # The -quickgelu config is OpenAI's own activation: with it the weights compute OpenAI CLIP ViT-L/14 exactly.
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai", device=self.device,
                                                                          cache_dir=os.path.join(self.checkpoints, "open_clip"))
            model.eval()
            self._clip = (model, preprocess, open_clip.get_tokenizer("ViT-L-14"), torch)
            self.meta["clip"] = {"library": "open_clip " + open_clip.__version__, "model": "ViT-L-14-quickgelu", "pretrained": "openai",
                                 "files": files_under(os.path.join(self.checkpoints, "open_clip"))}
        return self._clip

    def clip_image(self, arrays):
        model, preprocess, _, torch = self.clip()
        with torch.no_grad():
            batch = torch.stack([preprocess(Image.fromarray(a)) for a in arrays]).to(self.device)
            features = model.encode_image(batch).float()
            return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()

    def clip_text(self, texts):
        model, _, tokenizer, torch = self.clip()
        import open_clip
        with torch.no_grad():
            tokens = tokenizer(texts).to(self.device)
            features = model.encode_text(tokens).float()
            vectors = torch.nn.functional.normalize(features, dim=-1).cpu().numpy()
        # open_clip truncates silently at the context length: count the tokens the text would need.
        simple = open_clip.tokenizer.SimpleTokenizer()
        truncated = [len(simple.encode(t)) + 2 > 77 for t in texts]
        return vectors, truncated

    def lpips(self, a, b):
        if self._lpips is None:
            import lpips
            import torch
            # lpips 0.1.4 ships its linear layers as a pre-1.6 pickle, which torch.load refuses by default since 2.6:
            # build the net without them and load the package's own file explicitly.
            net = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
            weights = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "alex.pth")
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
            net = net.to(self.device).eval()
            self._lpips = (net, torch)
            self.meta["lpips"] = {"library": "lpips " + getattr(lpips, "__version__", "0.1.4"), "net": "alex", "version": "0.1",
                                  "files": files_under(os.path.join(self.checkpoints, "torch"))}
        net, torch = self._lpips
        with torch.no_grad():
            def tensor(x):
                return (torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]).to(self.device)
            return float(net(tensor(a), tensor(b)).item())

    def finish_meta(self):
        """The OCR models are fetched on first use: list the files once everything has run."""
        if self._ocr is not None:
            wanted = f"_{self.ocr_model}."
            listed = [f for directory in self._ocr_dirs for f in files_under(directory)]
            self.meta["ocr"]["files"] = [f for f in listed if wanted in f["file"] or "_cls_" in f["file"]]
        return self.meta

    def ocr(self, array):
        if self._ocr is None:
            import rapidocr
            from rapidocr import RapidOCR
            root = os.path.join(self.checkpoints, "rapidocr")
            os.makedirs(root, exist_ok=True)
            params = {"Global.log_level": "warning", "Global.model_root_dir": root, "Global.text_score": 0.3,
                      "Global.max_side_len": 4096}
            if self.threads > 0:
                params["EngineConfig.onnxruntime.intra_op_num_threads"] = self.threads
            if self.ocr_model != "small":
                from rapidocr import ModelType
                params.update({"Det.model_type": ModelType(self.ocr_model), "Rec.model_type": ModelType(self.ocr_model)})
            self._ocr = RapidOCR(params=params)
            self._ocr_dirs = (root, os.path.join(os.path.dirname(rapidocr.__file__), "models"))
            self.meta["ocr"] = {"library": "rapidocr " + _package_version("rapidocr"), "ocr_version": "PP-OCRv6",
                                "model_type": self.ocr_model}
        result = self._ocr(array[..., ::-1].copy())        # RapidOCR reads BGR arrays as OpenCV does
        if result is None or getattr(result, "txts", None) is None:
            return []
        boxes = result.boxes if result.boxes is not None else [None] * len(result.txts)
        lines = []
        for text, score, box in zip(result.txts, result.scores, boxes):
            y = float(np.mean([p[1] for p in box])) if box is not None else 0.0
            x = float(np.mean([p[0] for p in box])) if box is not None else 0.0
            lines.append({"text": text, "score": round(float(score), 4), "x": round(x, 1), "y": round(y, 1)})
        lines.sort(key=lambda line: (round(line["y"] / 24.0), line["x"]))      # reading order: rows, then left to right
        return lines


def _package_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "?"


def files_under(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if os.path.isfile(path) and not os.path.islink(path) and os.path.getsize(path) > 100_000 \
                and not path.endswith((".lock", ".json", ".txt")):
            out.append({"file": os.path.relpath(path, root), "bytes": os.path.getsize(path), "sha256": sha256_file(path)})
    return out


# ---------------------------------------------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------------------------------------------
def read_video(path):
    """(frames [N, H, W, 3] uint8, fps, audio dict or None). The audio is the file's own stream, else a .wav beside it."""
    import av
    frames, audio_chunks, rate, channels, fps = [], [], None, None, None
    with av.open(path) as container:
        video = container.streams.video[0] if container.streams.video else None
        if video is not None:
            fps = float(video.average_rate) if video.average_rate else None
            for frame in container.decode(video):
                frames.append(frame.to_ndarray(format="rgb24"))
    with av.open(path) as container:
        if container.streams.audio:
            stream = container.streams.audio[0]
            rate, channels = stream.rate, stream.channels
            for frame in container.decode(stream):
                data = frame.to_ndarray().astype(np.float64)
                if frame.format.name.startswith("s16"):
                    data /= 32768.0
                elif frame.format.name.startswith("s32"):
                    data /= 2147483648.0
                if not frame.format.is_planar:
                    data = data.reshape(-1, channels).T
                audio_chunks.append(data)
    audio = None
    if audio_chunks:
        samples = np.concatenate(audio_chunks, axis=1)
        audio = {"source": "stream", "samples": samples, "rate": rate, "channels": channels}
    else:
        sidecar = os.path.splitext(path)[0] + ".wav"
        if os.path.isfile(sidecar):
            with wave.open(sidecar, "rb") as w:
                rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
                raw = w.readframes(w.getnframes())
            dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
            data = np.frombuffer(raw, dtype=dtype).astype(np.float64)
            data = (data - 128) / 128.0 if width == 1 else data / float(2 ** (8 * width - 1))
            audio = {"source": "sidecar wav", "samples": data.reshape(-1, channels).T, "rate": rate, "channels": channels}
    return np.stack(frames) if frames else np.zeros((0, 1, 1, 3), np.uint8), fps, audio


def audio_summary(audio):
    if audio is None:
        return {"audio_present": False}
    samples = audio["samples"]
    return {"audio_present": True, "audio_source": audio["source"], "audio_rate": audio["rate"], "audio_channels": audio["channels"],
            "audio_seconds": samples.shape[1] / float(audio["rate"]), "audio_peak": float(np.max(np.abs(samples))) if samples.size else 0.0,
            "audio_rms": float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0,
            "audio_finite": bool(np.isfinite(samples).all())}


def warp_error(frames):
    """Mean |frame(t) - frame(t+1) sampled along the Farneback flow t -> t+1| over consecutive frames (0..255)."""
    import cv2
    errors = []
    for a, b in zip(frames[:-1], frames[1:]):
        ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        h, w = ga.shape
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        warped = cv2.remap(b, grid_x + flow[..., 0], grid_y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        errors.append(float(np.mean(np.abs(warped.astype(np.float32) - a.astype(np.float32)))))
    return float(np.mean(errors)) if errors else None


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------
def load_cases(cases_dir):
    cases = {}
    for path in glob.glob(os.path.join(cases_dir, "*.json")):
        spec = json.load(open(path, encoding="utf-8"))
        if "family" not in spec:
            continue
        family = spec["family"]
        cases[family] = {}
        if spec.get("prompts"):
            for item in json.load(open(os.path.join(cases_dir, spec["prompts"]), encoding="utf-8"))["t2i"]:
                cases[family]["t2i-" + item["id"]] = dict(item, kind="t2i")
        for group in ("edits", "videos"):
            for item in spec.get(group, []):
                cases[family][item["id"]] = item
    return cases


def pick(records):
    """{(family, cell, arm): (chosen record, all finished records of that key)}: the first measured, finished output."""
    chosen = {}
    for record in records:
        if record.get("status") != "ok" or not (record.get("output") or {}).get("exists"):
            continue
        if record.get("mode") == "server":
            continue                      # a session's pictures are timing evidence; the CLI runs carry the quality
        key = (record["family"], record["cell"], record["arm"])
        chosen.setdefault(key, []).append(record)
    out = {}
    for key, group in chosen.items():
        group.sort(key=lambda r: (r.get("purpose", "measure") != "measure", r.get("warmup", False), r.get("rep", 0)))
        out[key] = (group[0], group)
    return out


def box_mask(shape, box_pixels):
    mask = np.zeros(shape[:2], dtype=bool)
    x0, y0, x1, y1 = box_pixels
    mask[y0:y1, x0:x1] = True
    return mask


def score_image(models, record, case, wanted):
    path = record["output"]["path"]
    image = load_rgb(path)
    metrics = {"width": image.shape[1], "height": image.shape[0]}
    if "clip" in wanted:
        text = case.get("clip_text") or case.get("clip_target_text") or case["prompt"]
        vectors, truncated = models.clip_text([text])
        embedding = models.clip_image([image])[0]
        metrics["clip"] = 100.0 * float(embedding @ vectors[0])
        metrics["clip_text_truncated"] = bool(truncated[0])
    if "ocr" in wanted and case.get("ocr"):
        metrics.update(ocr_scores(case["ocr"], models.ocr(image)))
    references = record.get("references") or []
    if case.get("kind") in ("edit", "masked_edit") and references:
        source = load_rgb(references[0]["path"], size=(image.shape[1], image.shape[0]))
        metrics["source_resized"] = bool(Image.open(references[0]["path"]).size != (image.shape[1], image.shape[0]))
        box = None
        if record.get("request", {}).get("mask_pixels"):
            scale_x = image.shape[1] / Image.open(references[0]["path"]).size[0]
            scale_y = image.shape[0] / Image.open(references[0]["path"]).size[1]
            x0, y0, x1, y1 = record["request"]["mask_pixels"]
            box = [int(round(x0 * scale_x)), int(round(y0 * scale_y)), int(round(x1 * scale_x)), int(round(y1 * scale_y))]
        elif case.get("keep_box"):
            b = case["keep_box"]
            box = [int(round(b[0] * image.shape[1])), int(round(b[1] * image.shape[0])),
                   int(round(b[2] * image.shape[1])), int(round(b[3] * image.shape[0]))]
        if box:
            inside = box_mask(image.shape, box)
            difference = np.abs(image.astype(np.int16) - source.astype(np.int16))
            outside = difference[~inside]
            mse = float(np.mean(outside.astype(np.float64) ** 2))
            metrics["source_psnr_outside"] = None if mse == 0 else 10 * math.log10(255.0 * 255.0 / mse)
            metrics["outside_max_abs_difference"] = int(outside.max()) if outside.size else 0
            metrics["outside_differing_pixels"] = int(np.count_nonzero(difference.max(axis=-1)[~inside]))
            metrics["inside_mean_abs_difference"] = float(difference[inside].mean()) if inside.any() else None
            if case.get("kind") == "masked_edit":
                metrics["preserved_exact"] = bool(metrics["outside_max_abs_difference"] == 0)
        if "clip" in wanted and case.get("clip_source_text") and case.get("clip_target_text"):
            texts, _ = models.clip_text([case["clip_source_text"], case["clip_target_text"]])
            images = models.clip_image([source, image])
            d_image, d_text = images[1] - images[0], texts[1] - texts[0]
            denominator = float(np.linalg.norm(d_image) * np.linalg.norm(d_text))
            metrics["clip_directional"] = float(d_image @ d_text) / denominator if denominator > 0 else 0.0
    return metrics


def score_video(models, record, case, wanted):
    frames, fps, audio = read_video(record["output"]["path"])
    metrics = {"frames": int(frames.shape[0]), "width": int(frames.shape[2]), "height": int(frames.shape[1]), "fps": fps}
    metrics.update(audio_summary(audio))
    if frames.shape[0] == 0:
        return metrics
    if "clip" in wanted:
        text = case.get("clip_text") or case["prompt"]
        vectors, truncated = models.clip_text([text])
        index = np.unique(np.linspace(0, frames.shape[0] - 1, min(8, frames.shape[0])).round().astype(int))
        scores = 100.0 * (models.clip_image([frames[i] for i in index]) @ vectors[0])
        metrics.update(clip=float(scores.mean()), clip_min_frame=float(scores.min()), clip_frames=[int(i) for i in index],
                       clip_text_truncated=bool(truncated[0]))
    if "lpips" in wanted and frames.shape[0] > 1:
        values = [models.lpips(a, b) for a, b in zip(frames[:-1], frames[1:])]
        metrics.update(temporal_lpips=float(np.mean(values)), temporal_lpips_max=float(np.max(values)))
    if "warp" in wanted and frames.shape[0] > 1:
        metrics["warp_error"] = warp_error(frames)
    return metrics


def pair_images(models, a, b, wanted):
    x, y = load_rgb(a["output"]["path"]), load_rgb(b["output"]["path"])
    if x.shape != y.shape:
        return {"comparable": False, "reason": f"sizes differ: {x.shape[1]}x{x.shape[0]} vs {y.shape[1]}x{y.shape[0]}"}
    value = psnr(x, y)
    out = {"comparable": True, "identical": value is None, "psnr": value}
    if "ssim" in wanted:
        out["ssim"] = ssim(x, y)
    if "lpips" in wanted:
        out["lpips"] = models.lpips(x, y)
    return out


def pair_videos(models, a, b, wanted):
    fa, _, aa = read_video(a["output"]["path"])
    fb, _, ab = read_video(b["output"]["path"])
    if fa.shape != fb.shape:
        return {"comparable": False, "reason": f"shapes differ: {fa.shape} vs {fb.shape}"}
    values = [psnr(x, y) for x, y in zip(fa, fb)]
    finite = [v for v in values if v is not None]
    out = {"comparable": True, "identical": not finite, "psnr": float(np.mean(finite)) if finite else None,
           "psnr_min_frame": float(np.min(finite)) if finite else None}
    if "ssim" in wanted:
        out["ssim"] = float(np.mean([ssim(x, y) for x, y in zip(fa, fb)]))
    if "lpips" in wanted:
        index = np.unique(np.linspace(0, fa.shape[0] - 1, min(8, fa.shape[0])).round().astype(int))
        out["lpips"] = float(np.mean([models.lpips(fa[i], fb[i]) for i in index]))
    if aa is not None and ab is not None:
        n = min(aa["samples"].shape[1], ab["samples"].shape[1])
        u, v = aa["samples"][:, :n].ravel(), ab["samples"][:, :n].ravel()
        denominator = float(np.linalg.norm(u) * np.linalg.norm(v))
        out["audio_cosine"] = float(u @ v) / denominator if denominator > 0 else None
    return out


def same_noise(a, b, case):
    """Did the two engines start from the same initial latent? Their noise classes must match; an edit additionally
    needs the case to say so (TensorSharp keys a Qwen-Image edit's noise to its references unless told otherwise)."""
    if not a.get("noise_class") or a.get("noise_class") != b.get("noise_class"):
        return False
    if case.get("kind") in ("edit", "masked_edit", "multi_ref"):
        return bool(case.get("same_noise"))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", help="run JSONL files of media_eval.py")
    parser.add_argument("--out", help="scores JSONL to write (replaced)")
    parser.add_argument("--fetch", action="store_true", help="only download and load the metric checkpoints, print them, and exit")
    parser.add_argument("--cases-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases"))
    parser.add_argument("--checkpoints", default=os.path.join(sys.prefix, "checkpoints"),
                        help="where metric checkpoints are kept/downloaded (default: <venv>/checkpoints)")
    parser.add_argument("--metrics", default="clip,ocr,ssim,lpips,warp", help="comma-separated subset to compute")
    parser.add_argument("--ocr-model", default="medium", choices=("small", "medium"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch and ONNX Runtime (0 = their defaults); "
                        "keep it small when scoring beside other work")
    parser.add_argument("--cache", help="JSON cache of per-file scores (default: <out>.cache.json)")
    args = parser.parse_args()
    wanted = set(args.metrics.split(","))
    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    if args.fetch:
        models = Models(args.checkpoints, args.device, args.ocr_model)
        probe = np.full((64, 256, 3), 255, dtype=np.uint8)
        models.clip_image([probe]); models.clip_text(["a test"]); models.lpips(probe, probe); models.ocr(probe)
        text = Image.new("RGB", (640, 160), (255, 255, 255))
        from PIL import ImageDraw, ImageFont
        ImageDraw.Draw(text).text((20, 40), "MEDIA EVAL 2027", fill=(0, 0, 0), font=ImageFont.load_default(size=56))
        print("OCR probe:", [line["text"] for line in models.ocr(np.asarray(text))])
        print(json.dumps(models.finish_meta(), indent=1))
        return 0
    if not args.runs or not args.out:
        parser.error("--runs and --out are required (or --fetch)")
    cases = load_cases(args.cases_dir)
    records = [r for path in args.runs for r in read_jsonl(path)]
    chosen = pick(records)
    models = Models(args.checkpoints, args.device, args.ocr_model)
    models.threads = args.threads
    cache_path = args.cache or args.out + ".cache.json"
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    try:
        cache = json.load(open(cache_path))
    except (OSError, ValueError):
        cache = {}
    lines = []
    tag = f"v{SCORE_VERSION}|{','.join(sorted(wanted))}|{args.ocr_model}"
    for index, (key, (record, group)) in enumerate(sorted(chosen.items())):
        family, cell, arm = key
        case = cases.get(family, {}).get(record["case"])
        if case is None:
            print(f"skip {key}: case {record['case']} is not in {args.cases_dir}", file=sys.stderr)
            continue
        sha = record["output"]["sha256"]
        references = "|".join(r["sha256"] for r in record.get("references") or [])
        cache_key = f"{tag}|{family}|{record['case']}|{sha}|{references}"
        if cache_key not in cache:
            video = record["output"]["path"].endswith((".mp4", ".webm", ".avi"))
            cache[cache_key] = (score_video if video else score_image)(models, record, case, wanted)
            json.dump(cache, open(cache_path, "w"))
        hashes = sorted({r["output"]["sha256"] for r in group})
        lines.append({"type": "output", "machine": record["machine"], "family": family, "cell": cell, "case": record["case"],
                      "kind": case.get("kind"), "tags": case.get("tags", []), "arm": arm, "variant": record["variant"],
                      "size": record["size"], "seed": record["seed"], "model_set": record.get("model_set"),
                      "output": record["output"]["path"], "sha256": sha, "finished_runs": len(group),
                      "same_bytes_every_run": len(hashes) == 1, "metrics": cache[cache_key]})
        print(f"[{index + 1}/{len(chosen)}] {cell} {arm}: " + ", ".join(
            f"{k} {v:.3f}" for k, v in cache[cache_key].items() if isinstance(v, float)), flush=True)
    by_cell = {}
    for (family, cell, arm), (record, _) in chosen.items():
        by_cell.setdefault((family, cell), {})[arm] = record
    for (family, cell), arms in sorted(by_cell.items()):
        names = sorted(arms)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                a, b = arms[first], arms[second]
                case = cases.get(family, {}).get(a["case"], {})
                cache_key = f"{tag}|pair|{a['output']['sha256']}|{b['output']['sha256']}"
                if cache_key not in cache:
                    video = a["output"]["path"].endswith((".mp4", ".webm", ".avi"))
                    cache[cache_key] = (pair_videos if video else pair_images)(models, a, b, wanted)
                    json.dump(cache, open(cache_path, "w"))
                lines.append({"type": "pair", "machine": a["machine"], "family": family, "cell": cell, "case": a["case"],
                              "kind": case.get("kind"), "variant": a["variant"], "size": a["size"], "seed": a["seed"],
                              "arm_a": first, "arm_b": second, "same_noise": same_noise(a, b, case), "metrics": cache[cache_key]})
                m = cache[cache_key]
                print(f"pair {cell} {first} vs {second}: same_noise={lines[-1]['same_noise']} psnr={m.get('psnr')} "
                      f"ssim={m.get('ssim')} lpips={m.get('lpips')}", flush=True)
    freeze = os.path.join(sys.prefix, "media-eval-freeze.txt")
    meta = {"type": "meta", "score_version": SCORE_VERSION, "metrics": sorted(wanted), "device": args.device,
            "checkpoints": models.finish_meta(), "python": sys.version.split()[0],
            "packages": open(freeze).read().split() if os.path.isfile(freeze) else None}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        for line in [meta] + lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"wrote {len(lines)} score line(s) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
