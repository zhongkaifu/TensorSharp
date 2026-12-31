#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Sophon-Realtime as its project defines it, in torch: what the probes compare TensorSharp with.

    reference.py ear OUT_DIR WAV...
        NAME.mel.npy, NAME.enc.npy, NAME.rows.npy: the mel features, the encoder's rows and the projected rows (F32, CPU)
    reference.py talker OUT_DIR CASES.json [--device cpu|cuda]
        the talker's greedy reply to each text, in F32: NAME.prompt.npy, .hidden.npy, .logits.npy (first 64 frames), .codes.npy,
        .plogits.npy (the code predictor's, first 16 frames), .wav.npy, .wav and .json.
        CASES.json: [{"name", "text", "lang", "voice" ("chelsie" when left out), "frames" (at most this many)}]
    reference.py conversations CLIP_DIR REPLY_DIR OUT_DIR
        conversations of one to four turns made of the clips and of the project's own spoken replies to them (REPLY_DIR: what
        http-replies.py --reference wrote): OUT_DIR/contexts.json and OUT_DIR/clips/*.wav, at 16 kHz
    reference.py context CONTEXTS.json CLIP_DIR OUT.json [--dtype bf16|f32] [--device cpu|cuda] [--new N] [--only NAME,...]
                 [--gguf FILE] [--force EARLIER.json]
        the thinker's greedy answer to whole conversations {NAME: [{"role", "content", "audios": [path]}]}, with how likely
        each token was. --gguf takes the thinker's weights from a GGUF; --force follows the tokens of an earlier output
    reference.py thoughts OUT_DIR SET=REPLIES.jsonl... [--n N]
        Sophon-Realtime v2: the first N questions of each set as its project's own server answered them (spoken-questions.py --reference),
        as conversations for `context`: SET.ID.thinks (the question and the thought that followed) and SET.ID.speaks (the question
        and that thought, and the reply that followed). OUT_DIR/contexts.json names the clips the replies name
    reference.py voice OUT_DIR WAV...
        whose voice each recording has, as the talker takes it: NAME.voicemel.npy and NAME.voice.npy, the features and the speaker
        encoder's vector (F32, CPU; the same encoder in both releases, by v2's code), of at most the first 12 seconds at 24 kHz
    reference.py picture OUT_DIR IMAGE...
        Sophon-Realtime v2: what the thinker sees in each picture: NAME.pixels.npy [channels][height][width], the picture as its processor
        prepares it, and NAME.seen.npy, the encoder's rows (F32, CPU)
    reference.py turns URL OUT.json WAV...
        the project's question whether the user has finished speaking, asked of its running server over clips cut at several
        points: [{"name", "lang", "samples", "said", "p": [finished, unfinished, back-channel, hesitating]}]

Clips are 16 kHz mono; a name that begins with en_ is English, any other Chinese. It runs in the Python environment that the
project's flash/install.sh makes (torch, transformers, vllm-omni, soundfile, soxr), and finds the project by

    SOPHON_SOURCE   a checkout of https://github.com/adventists-ai/sophon-realtime
    SOPHON_MODEL    a download of adventists-ai/Sophon-Realtime-4B-Flash (thinker/, talker/, voices/)
    SOPHON_EAR      ear/ear.safetensors of adventists-ai/Sophon-Realtime-4B-Flash-MLX

`ear`, `talker` and `context` also run for adventists-ai/Sophon-Realtime-v2-29B as SOPHON_MODEL, whose own code (minimal/) they use, with
the ear of adventists-ai/Sophon-Realtime-v2-29B-MLX. There `context` scores what follows each conversation ("follow") in one pass, in
BF16; layers that the GPU has no room for (--layers) are held in host memory.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
import types
import urllib.request
import wave

import numpy as np
import soundfile

SOURCE, MODEL, EAR = (os.environ.get(name, "") for name in ("SOPHON_SOURCE", "SOPHON_MODEL", "SOPHON_EAR"))
AUDIO = "<|audio|>"
V2 = os.path.isdir(f"{MODEL}/minimal/sophon_thinker")


def name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def language_of(name):
    return "en" if name.startswith("en_") else "zh"


def read_clip(path):
    samples, rate = soundfile.read(path, dtype="float32")
    assert rate == 16000, f"{path}: {rate} Hz, not 16000"
    return samples if samples.ndim == 1 else samples.mean(1)


def system_prompts():
    with open(f"{SOURCE}/flash/config/system_prompt.json", encoding="utf-8") as f:
        return json.load(f)


# ---- The ear -------------------------------------------------------------------------------------------------------------

class Ear:
    """The project's encoder and projector, in F32 on the CPU."""

    def __init__(self):
        import torch
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor

        if V2:
            sys.path.insert(0, f"{MODEL}/minimal")
            from sophon_thinker.modeling_duplexjev import DuplexJevConfig, DuplexJevProjector
            from sophon_thinker.modeling_qwen3_asr_encoder import Qwen3ASREncoder
            from sophon_thinker.processing import SophonRealtimeProcessor
        else:
            # The project's package imports its training framework, which its modelling code does without.
            sys.path.insert(0, f"{SOURCE}/finetune")
            sys.modules.setdefault("swift", types.ModuleType("swift"))
            package = types.ModuleType("sophon_swift")
            package.__path__ = [f"{SOURCE}/finetune/sophon_swift"]
            sys.modules["sophon_swift"] = package
            from sophon_swift.modeling_duplexjev import DuplexJevConfig, DuplexJevProjector
            from sophon_swift.modeling_qwen3_asr_encoder import Qwen3ASREncoder
            from sophon_swift.processing import SophonRealtimeProcessor

        with open(f"{MODEL}/thinker/config.json", encoding="utf-8") as f:
            config = DuplexJevConfig(**{k: v for k, v in json.load(f).items() if k not in ("architectures", "model_type")})
        weights = {k: v.float() for k, v in load_file(EAR).items()}
        part = lambda prefix: {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        self.torch = torch
        self.encoder = Qwen3ASREncoder(config.audio_config).float().eval()
        self.projector = DuplexJevProjector(config).float().eval()
        missing = self.encoder.load_state_dict(part("audio_tower."), strict=False)
        self.projector.load_state_dict(part("multi_modal_projector."), strict=True)
        print("ear:", missing, file=sys.stderr)
        self.processor = SophonRealtimeProcessor(None, WhisperFeatureExtractor.from_pretrained(f"{MODEL}/thinker"))

    def hear(self, samples):
        """The mel features, the encoder's rows and the projected rows: every row the encoder gives, as the server's prompt has them."""
        features, encoded, rows = self.processor.audio_features([samples]), [], []
        with self.torch.no_grad():
            for values, length in zip(features["audio_values"], features["audio_lens"]):
                hidden = self.encoder(values[None, :, :int(length)].float(), audio_len=length[None])
                hidden = hidden.last_hidden_state if hasattr(hidden, "last_hidden_state") else hidden[0] if isinstance(hidden, tuple) else hidden
                hidden = hidden if hidden.ndim == 3 else hidden[None]
                encoded.append(hidden[0])
                rows.append(self.projector(hidden)[0])
        return features["audio_values"], self.torch.cat(encoded), self.torch.cat(rows)


def ear(a):
    os.makedirs(a.out, exist_ok=True)
    reference = Ear()
    for path in a.wavs:
        mel, encoded, rows = reference.hear(read_clip(path))
        for kind, values in (("mel", mel), ("enc", encoded), ("rows", rows)):
            np.save(f"{a.out}/{name_of(path)}.{kind}.npy", values.numpy())
        print(name_of(path), "rows", tuple(rows.shape), "norm", float(rows.norm()), flush=True)


# ---- The talker ----------------------------------------------------------------------------------------------------------

SILENT_CODES = [212, 215, 462, 619, 690, 763, 951, 1181, 1318, 1657, 1879, 1995]
LANGUAGE_CODES = dict(zh=2055, en=2050, de=2053, es=2054, ja=2058, fr=2061, ko=2064, ru=2069, it=2070, pt=2071)
THINK, THINK_BOS, THINK_EOS, PAD, BOS, END = 2154, 2156, 2157, 2148, 2149, 2150
TEXT_PAD, TEXT_BOS, TEXT_EOS = 151671, 151672, 151673
VOICES_V2 = dict(chelsie=3067, chelsie_zh=3068)  # rows of the talker's code table
ASSISTANT = [151644, 77091, 198]


def talker(a):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
    from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    device, F = a.device, torch.nn.functional
    file = safe_open(f"{MODEL}/talker/model.safetensors", "pt", device="cpu")
    tensor = lambda name: file.get_tensor(name).float().to(device)

    def decoder(prefix, width, inner, layers):
        config = Qwen3Config(vocab_size=8, hidden_size=width, intermediate_size=inner, num_hidden_layers=layers, num_attention_heads=16,
                             num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, max_position_embeddings=32768,
                             rope_parameters={"rope_type": "default", "rope_theta": 1e6}, attention_bias=False, attn_implementation="sdpa")
        model = Qwen3Model(config).float().eval()
        state = {n[len(prefix):]: file.get_tensor(n).float() for n in file.keys() if n.startswith((prefix + "layers.", prefix + "norm."))}
        model.load_state_dict({**state, "embed_tokens.weight": model.embed_tokens.weight.clone()}, strict=True)
        return model.to(device)

    speaker = decoder("talker.model.", 2048, 6144, 28)
    predictor = decoder("talker.code_predictor.model.", 1024, 3072, 5)
    words = file.get_tensor("talker.model.text_embedding.weight")
    word_layers = [tensor(f"talker.text_projection.linear_fc{i}.{kind}") for i in (1, 2) for kind in ("weight", "bias")]
    first_codes, first_head = tensor("talker.model.codec_embedding.weight"), tensor("talker.codec_head.weight")
    narrow = [tensor(f"talker.code_predictor.small_to_mtp_projection.{kind}") for kind in ("weight", "bias")]
    codes = [tensor(f"talker.code_predictor.model.codec_embedding.{i}.weight") for i in range(15)]
    heads = [tensor(f"talker.code_predictor.lm_head.{i}.weight") for i in range(15)]
    text_rows = lambda ids: F.linear(F.silu(F.linear(words[torch.tensor(ids)].float().to(device), *word_layers[:2])), *word_layers[2:])
    code_rows = lambda ids: first_codes[torch.tensor(ids, device=device)]
    codec = Qwen3TTSTokenizerV2Model.from_pretrained(f"{MODEL}/talker/speech_tokenizer", dtype=torch.float32).to(device).eval()
    # from_pretrained makes the model on the meta device, which leaves the rotary table (a buffer that no file holds) unset.
    codec.decoder.pre_transformer.rotary_emb.inv_freq = (1.0 / 10000 ** (torch.arange(0, 64, 2).float() / 64)).to(device)
    tokenizer = AutoTokenizer.from_pretrained(f"{MODEL}/{'talker' if V2 else 'thinker'}")

    allowed = torch.full((3072,), float("-inf"), device=device)
    allowed[1:2048] = 0
    allowed[END] = 0
    silent = torch.zeros(3072, device=device)
    silent[SILENT_CODES] = float("-inf")

    def rest_of_frame(hidden, first):
        rows = torch.stack([F.linear(hidden, *narrow), F.linear(code_rows([first])[0], *narrow)])[None]
        frame, logits = [first], []
        for step in range(15):
            logits.append(heads[step] @ predictor(inputs_embeds=rows).last_hidden_state[0, -1])
            frame.append(int(logits[-1].argmax()))
            rows = torch.cat([rows, F.linear(codes[step][frame[-1]], *narrow)[None, None]], 1)
        return frame, torch.stack(logits)

    with open(a.cases, encoding="utf-8") as f:
        cases = json.load(f)
    for case in cases:
        name, language, voice = case["name"], case["lang"], case.get("voice", "chelsie")
        ids = tokenizer(case["text"], add_special_tokens=False)["input_ids"]
        voice = code_rows([VOICES_V2[voice]]) if V2 else torch.load(f"{MODEL}/voices/{voice}_{language}.pt", map_location="cpu", weights_only=True).reshape(1, -1).float().to(device)
        style = torch.cat([code_rows([THINK, THINK_BOS, LANGUAGE_CODES[language], THINK_EOS]), voice, code_rows([PAD, BOS])])
        pad = text_rows([TEXT_PAD])
        prompt = torch.cat([text_rows(ASSISTANT), torch.cat([pad.expand(5, -1), text_rows([TEXT_BOS])]) + style[:-1], text_rows(ids[:1]) + style[-1:]])
        rest = [text_rows([i]) for i in ids[1:]] + [text_rows([TEXT_EOS])]
        started = time.time()
        step = speaker(inputs_embeds=prompt[None], use_cache=True)
        frames, hiddens, logits, others, seen = [], [], [], [], set()
        for n in range(min(case.get("frames", 400), 12 * len(ids) + 60)):
            hidden = step.last_hidden_state[0, -1]
            raw = first_head @ hidden
            hiddens.append(hidden.cpu().numpy())
            logits.append(raw.cpu().numpy())
            choice = raw + allowed + (silent if n < 6 else 0)
            if n < len(rest) - 1 or n < 2:  # the text is still open, and two frames at least
                choice[END] = float("-inf")
            if seen:
                again = torch.tensor(sorted(seen), device=device)
                choice[again] = torch.where(choice[again] > 0, choice[again] / 1.05, choice[again] * 1.05)
            first = int(choice.argmax())
            if first == END:
                break
            seen.add(first)
            frame, predicted = rest_of_frame(hidden, first)
            frames.append(frame)
            others.append(predicted.cpu().numpy())
            row = code_rows([first]) + sum(codes[i][frame[i + 1]] for i in range(15))[None] + (rest[n] if n < len(rest) else pad)
            step = speaker(inputs_embeds=row[None], past_key_values=step.past_key_values, use_cache=True)
        frames = np.array(frames, dtype=np.int32)
        seconds = time.time() - started
        samples = codec.decoder._forward_exact(torch.tensor(frames.T[None].astype(np.int64), device=device))[0, 0].cpu().numpy()
        for kind, values in (("prompt", prompt.cpu().numpy()), ("hidden", np.array(hiddens)), ("logits", np.array(logits[:64])),
                             ("codes", frames), ("plogits", np.array(others[:16])), ("wav", samples)):
            np.save(f"{a.out}/{name}.{kind}.npy", values)
        soundfile.write(f"{a.out}/{name}.wav", samples, 24000)
        with open(f"{a.out}/{name}.json", "w", encoding="utf-8") as f:
            json.dump(dict(case, ids=ids, frames=len(frames)), f, ensure_ascii=False)
        print(f"{name}: {len(ids)} text tokens, {len(frames)} frames in {seconds:.1f} s, rms {float(np.sqrt((samples ** 2).mean())):.4f}", flush=True)


# ---- The thinker ---------------------------------------------------------------------------------------------------------

def conversations(a):
    import soxr
    os.makedirs(f"{a.out}/clips", exist_ok=True)
    prompts, contexts, chance = system_prompts(), {}, random.Random(1228)
    with open(f"{a.replies}/greedy.json", encoding="utf-8") as f:
        names = sorted({r["name"] for r in json.load(f)})
    for name in names:
        shutil.copy(f"{a.clips}/{name}.wav", f"{a.out}/clips/{name}.user.wav")
        samples, rate = soundfile.read(f"{a.replies}/{name}.greedy.0.wav", dtype="float32")
        soundfile.write(f"{a.out}/clips/{name}.reply.wav", soxr.resample(samples, rate, 16000), 16000, subtype="PCM_16")

    def add(turns, language, tag, first):
        for count in range(first, len(turns) + 1):
            messages = [{"role": "system", "content": prompts[language], "audios": []}]
            for i, name in enumerate(turns[:count]):
                messages.append({"role": "user", "content": "", "audios": [f"{name}.user.wav"]})
                if i < count - 1:
                    messages.append({"role": "assistant", "content": "", "audios": [f"{name}.reply.wav"]})
            contexts[f"{tag}.{count}"] = messages

    for language, many in (("zh", 16), ("en", 4)):
        spoken = [n for n in names if language_of(n) == language]
        for name in spoken:
            add([name], language, name, 1)
        for i in range(many if len(spoken) >= 4 else 0):
            add(chance.sample(spoken, 4), language, f"{language}{i:02d}", 2)
    with open(f"{a.out}/contexts.json", "w", encoding="utf-8") as f:
        json.dump(contexts, f, ensure_ascii=False, indent=1)
    print(len(contexts), "conversations")


GGUF_NAMES = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}
GGUF_PARTS = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
              "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "attn_norm": "input_layernorm",
              "ffn_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}


def thinker_weights(gguf, dtype):
    import torch
    if gguf:
        from gguf import GGUFReader
        from gguf.quants import dequantize
        state = {}
        for t in GGUFReader(gguf).tensors:
            parts = t.name.split(".")
            name = f"model.layers.{parts[1]}.{GGUF_PARTS[parts[2]]}" if parts[0] == "blk" else GGUF_NAMES[parts[0]]
            values = np.array(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape([int(d) for d in reversed(t.shape)])
            state[name + ".weight"] = torch.from_numpy(values).to(dtype)
    else:
        from safetensors.torch import load_file
        with open(f"{MODEL}/thinker/model.safetensors.index.json", encoding="utf-8") as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        weights = {k: v for file in files for k, v in load_file(f"{MODEL}/thinker/{file}").items()}
        prefix = next(k for k in weights if k.endswith("embed_tokens.weight"))[:-len("model.embed_tokens.weight")]
        state = {k[len(prefix):]: v.to(dtype) for k, v in weights.items()
                 if k.startswith(prefix) and k[len(prefix):].startswith(("model.", "lm_head"))}
    state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
    return state


def thoughts(a):
    prompt = lambda name: open(f"{MODEL}/prompts/{name}.txt", encoding="utf-8").read().strip()
    facts, system, contexts = prompt("about"), prompt("system_en"), {}
    for named in a.sets:
        name, path = named.split("=", 1)
        seen = []
        for reply in map(json.loads, open(path, encoding="utf-8")):
            if reply["id"] in seen or not reply["thought"] or not reply["text"] or len(seen) >= a.n:
                continue
            seen.append(reply["id"])
            asked = lambda told: [{"role": "system", "content": told}, {"role": "user", "content": "", "audios": [reply["id"] + ".wav"]}]
            contexts[f"{name}.{reply['id']}.thinks"] = dict(messages=asked(facts), opening="", follow=reply["thought"].strip() + "\n</think>")
            contexts[f"{name}.{reply['id']}.speaks"] = dict(messages=asked(system), opening="[think-level: 1]\n" + reply["thought"].strip() + "\n</think>\n\n",
                                                            follow=reply["text"].strip() + "<|im_end|>")
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/contexts.json", "w", encoding="utf-8") as f:
        json.dump(contexts, f, ensure_ascii=False, indent=1)
    print(len(contexts), "conversations")


def context_v2(a):
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, f"{MODEL}/minimal")
    from sophon_thinker.modeling_duplexjev import DuplexJevConfig, DuplexJevForConditionalGeneration
    from sophon_thinker.modeling_qwen3_asr_encoder import _get_feat_extract_output_lengths as columns_of
    from sophon_thinker.processing import SophonRealtimeProcessor
    from transformers import WhisperFeatureExtractor
    folder = f"{MODEL}/thinker"
    config, tokenizer = DuplexJevConfig.from_pretrained(folder), AutoTokenizer.from_pretrained(folder)
    whole = ["audio_tower", "multi_modal_projector", "language_model.model.embed_tokens", "language_model.model.norm", "language_model.model.rotary_emb",
             "language_model.lm_head"]
    places = {part: 0 for part in whole} | {f"language_model.model.layers.{i}": 0 if i < a.layers else "cpu" for i in range(config.num_hidden_layers)}
    model = DuplexJevForConditionalGeneration.from_pretrained(folder, config=config, dtype=torch.bfloat16, device_map=places).eval()
    processor = SophonRealtimeProcessor(tokenizer, WhisperFeatureExtractor.from_pretrained(folder), audio_token_index=config.audio_token_index)
    with open(a.contexts, encoding="utf-8") as f:
        contexts = json.load(f)
    out, tokens, first, surprise = {}, 0, 0, 0.0
    for name, asked in contexts.items():
        if a.only and name not in a.only.split(","):
            continue
        started = time.time()
        clips = [read_clip(os.path.join(a.clips, os.path.basename(p))) for m in asked["messages"] for p in m.get("audios", [])]
        heard = processor.audio_features(clips)
        # Every row the ear makes of a clip, as its servers have them ("audio_full_length" of the configuration): this code leaves the last ones out.
        del heard["tokens_per_clip"]
        heard["audio_token_len"] = torch.ceil(columns_of(heard["audio_lens"]) / config.stack_factor).to(torch.int64)
        pieces, rows = iter(heard["audio_token_len"].tolist()), []
        for clip in clips:
            rows.append(sum(next(pieces) for _ in range(-(-len(processor._align(clip)) // (160 * processor.audio_context_size)))))
        rendered = tokenizer.apply_chat_template([{"role": m["role"], "content": (m["content"] or "") + AUDIO * len(m.get("audios", []))} for m in asked["messages"]],
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids, waiting = [], iter(rows)
        for token in tokenizer(rendered, add_special_tokens=False).input_ids:
            ids += [token] * next(waiting) if token == config.audio_token_index else [token]
        asked_tokens = len(ids)
        ids += tokenizer(asked["opening"], add_special_tokens=False).input_ids if asked["opening"] else []
        follow = tokenizer(asked["follow"], add_special_tokens=False).input_ids
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids + follow], device=0), use_cache=False, logits_to_keep=len(follow) + 1,
                           **{k: v.to(0) for k, v in heard.items()}).logits[0, :-1].float()
        chances = torch.log_softmax(logits, -1)
        likely = chances[torch.arange(len(follow)), torch.tensor(follow, device=chances.device)]
        best = chances.argmax(-1).tolist()
        out[name] = dict(prompt_tokens=asked_tokens, opening=asked["opening"], ids=follow, p=[float(f"{x:.6g}") for x in likely.exp().tolist()], best=best,
                         best_p=[round(x, 6) for x in chances.max(-1).values.exp().tolist()])
        tokens, first, surprise = tokens + len(follow), first + sum(x == y for x, y in zip(best, follow)), surprise - float(likely.sum())
        print(f"{name}: {asked_tokens} prompt tokens, {len(follow)} followed, first choices {sum(x == y for x, y in zip(best, follow))}, "
              f"{-float(likely.mean()):.4f} a token, {time.time() - started:.1f} s", flush=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
    print(f"{len(out)} conversations, {tokens} tokens: {100 * first / tokens:.1f}% are the first choice, negative log-likelihood {surprise / tokens:.4f} a token")


def context(a):
    if V2:
        return context_v2(a)
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    reference, tokenizer = Ear(), AutoTokenizer.from_pretrained(f"{MODEL}/thinker")
    with open(f"{MODEL}/thinker/config.json", encoding="utf-8") as f:
        raw = json.load(f)
    config = Qwen3Config(**{k: v for k, v in raw.get("text_config", raw).items() if k not in ("architectures", "model_type")})
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    missing = model.load_state_dict(thinker_weights(a.gguf, dict(bf16=torch.bfloat16, f32=torch.float32)[a.dtype]), strict=False, assign=True)
    print("thinker:", missing, file=sys.stderr)
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)  # its table is not in the file either
    model = model.to(a.device).eval()
    audio = tokenizer.convert_tokens_to_ids(AUDIO)
    with open(a.contexts, encoding="utf-8") as f:
        contexts = json.load(f)
    forced = {}
    if a.force:
        with open(a.force, encoding="utf-8") as f:
            forced = json.load(f)
    out = {}
    for name, messages in contexts.items():
        if a.only and name not in a.only.split(","):
            continue
        started = time.time()
        clips = [read_clip(os.path.join(a.clips, os.path.basename(p))) for m in messages for p in m.get("audios", [])]
        rows = [reference.hear(clip)[2] for clip in clips]
        rendered = tokenizer.apply_chat_template([{"role": m["role"], "content": (m["content"] or "") + AUDIO * len(m.get("audios", []))} for m in messages],
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids, places, waiting = [], [], iter(rows)
        for token in tokenizer(rendered, add_special_tokens=False).input_ids:
            if token == audio:
                places.append(len(ids))
                ids += [audio] * len(next(waiting))
            else:
                ids.append(token)
        embedded = model.model.embed_tokens(torch.tensor([ids], device=a.device)).clone()
        for at, heard in zip(places, rows):
            embedded[0, at:at + len(heard)] = heard.to(embedded.dtype).to(embedded.device)
        with torch.no_grad():
            step = model(inputs_embeds=embedded, use_cache=True)
            chances = torch.softmax(step.logits[0, -1].float(), -1)
            likeliest = [(tokenizer.decode([int(i)]), round(float(p), 4)) for p, i in zip(*torch.topk(chances, 8))]
            follow, answer, likely = forced.get(name, {}).get("ids"), [], []
            while len(answer) < (len(follow) if follow else a.new):
                token = follow[len(answer)] if follow else int(chances.argmax())
                if not follow and token in (151645, 151643):
                    break
                answer.append(token)
                likely.append(float(chances[token]))
                step = model(input_ids=torch.tensor([[token]], device=a.device), past_key_values=step.past_key_values, use_cache=True)
                chances = torch.softmax(step.logits[0, -1].float(), -1)
        out[name] = dict(prompt_tokens=len(ids), rows=[len(r) for r in rows], seconds=[round(len(c) / 16000, 2) for c in clips], top=likeliest,
                         text=tokenizer.decode(answer), ids=answer, p=[round(p, 5) for p in likely])
        print(name, json.dumps(out[name], ensure_ascii=False), f"{time.time() - started:.1f} s", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


# ---- Whose turn it is ----------------------------------------------------------------------------------------------------

TURN = {
    "zh": ("用户现在处于什么话轮状态？", ["话说完了，可以接话", "句子没说完，还在继续", "简短附和，不是要接话", "还在组织语言，或要求先等一下"]),
    "en": ("Has the user finished speaking?", ["finished, the assistant can reply", "not finished, still talking",
                                               "just a backchannel, not taking the turn", "hesitating or asking to wait"]),
}
WORDS = {
    "zh": ("问题：{}", "选项：", "请只回答正确选项的字母。", "用户说：" + AUDIO, "助手刚才说的是：“{}”"),
    "en": ("Question: {}", "Options:", "Answer with only the letter of the correct option.", "The user said: " + AUDIO, 'The assistant had just said: "{}"'),
}
GREETING = {"zh": "你好呀，有什么想聊的吗？", "en": "Hi there, what would you like to talk about?"}


def turn_question(language, said):
    """The question as the project puts it, and the order it gives the options in."""
    question, options = TURN[language]
    ask, choices, instruction, heard, before = WORDS[language]
    key = "\x1f".join(["turn", "\x1e".join(options), "0"]).encode()
    order = list(range(len(options)))
    random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")).shuffle(order)
    said = " ".join(said.split())[-300:]
    lines = [ask.format(question), "", choices] + [f"{'ABCD'[i]}. {options[j]}" for i, j in enumerate(order)] + ["", instruction]
    return (before.format(said) + "\n\n" if said else "") + heard + "\n\n" + "\n".join(lines), order


def turns(a):
    with urllib.request.urlopen(a.url + "/v1/models") as r:
        model = json.load(r)["data"][0]["id"]

    def ask(samples, language, said):
        clip = io.BytesIO()
        with wave.open(clip, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        text, order = turn_question(language, said)
        body = {"model": model, "modalities": ["text"], "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
                "sampling_params_list": [{"temperature": 0.0, "max_tokens": 1, "logprobs": 20}], "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [{"type": "text", "text": text}, {"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(clip.getvalue()).decode(), "format": "wav"}}]}]}
        request = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as r:
            tokens = json.load(r)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        best = {}
        for token in tokens:
            letter = token["token"].strip()
            best[letter] = max(best.get(letter, -1e9), token["logprob"])
        scores = np.array([best.get(letter, -1e9) for letter in "ABCD"])
        scores = np.exp(scores - scores.max())
        return [float(scores[order.index(j)] / scores.sum()) for j in range(4)]

    rows = []
    for path in a.wavs:
        name, samples = name_of(path), read_clip(path)
        language, loud = language_of(name), np.nonzero(np.abs(samples) > 0.02)[0]
        end = int(loud[-1]) if len(loud) else len(samples)
        for part in (0.3, 0.55, 0.8, 1.0):
            cut = int(end * part)
            for said in ("", GREETING[language]) if part in (0.55, 1.0) else ("",):
                p = ask(np.concatenate([samples[:cut], np.zeros(3200, np.float32)]), language, said)
                rows.append(dict(name=name, lang=language, frac=part, samples=cut, said=said, p=p))
        print(name, [(r["frac"], bool(r["said"]), [round(p, 3) for p in r["p"]]) for r in rows if r["name"] == name], flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


# ---- A voice from a recording --------------------------------------------------------------------------------------------

def voice(a):
    import torch
    from safetensors import safe_open

    # The package imports what its own tokenizers of recordings need, which a voice does without.
    for name in ("qwen_tts", "qwen_tts.core", "qwen_tts.core.models", "qwen_tts.inference"):
        package = types.ModuleType(name)
        package.__path__ = [f"{MODEL}/minimal/{name.replace('.', '/')}"]
        sys.modules[name] = package
    sys.modules["qwen_tts.inference.qwen3_tts_tokenizer"] = types.SimpleNamespace(Qwen3TTSTokenizer=None)
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram

    with open(f"{MODEL}/talker/config.json", encoding="utf-8") as f:
        encoder = Qwen3TTSSpeakerEncoder(Qwen3TTSSpeakerEncoderConfig(**json.load(f)["speaker_encoder_config"])).float().eval()
    prefix = "speaker_encoder."
    with safe_open(f"{MODEL}/talker/model.safetensors", "pt") as f:
        encoder.load_state_dict({k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)})
    os.makedirs(a.out, exist_ok=True)
    for path in a.wavs:
        samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
        samples = np.ascontiguousarray(samples.mean(1)[:12 * rate])
        if rate != 24000:
            import soxr
            samples = soxr.resample(samples, rate, 24000)
        with torch.no_grad():
            mel = mel_spectrogram(torch.from_numpy(samples)[None], n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256, win_size=1024,
                                  fmin=0, fmax=12000).transpose(1, 2).contiguous()
            vector = encoder(mel)[0]
        np.save(f"{a.out}/{name_of(path)}.voicemel.npy", mel[0].numpy())
        np.save(f"{a.out}/{name_of(path)}.voice.npy", vector.numpy())
        print(name_of(path), tuple(mel.shape), f"|v| {float(vector.norm()):.4f}", flush=True)


def picture(a):
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    with open(f"{MODEL}/vision/config.json", encoding="utf-8") as f:
        config = Qwen3_5VisionConfig(**json.load(f)["vision_config"])
    config._attn_implementation = "eager"
    encoder = Qwen3_5VisionModel(config).float().eval()
    prefix = "model.visual."
    encoder.load_state_dict({k[len(prefix):]: v.float() for k, v in load_file(f"{MODEL}/vision/visual.safetensors").items()})
    processor = AutoImageProcessor.from_pretrained(f"{MODEL}/vision")
    os.makedirs(a.out, exist_ok=True)
    for path in a.wavs:
        made = processor(images=[Image.open(path).convert("RGB")], return_tensors="pt")
        (_, high, wide), size, merge = made["image_grid_thw"][0].tolist(), config.patch_size, config.spatial_merge_size
        with torch.no_grad():
            seen = encoder(made["pixel_values"], grid_thw=made["image_grid_thw"])
        seen = getattr(seen, "pooler_output", seen)
        seen = torch.cat(list(seen)) if isinstance(seen, (list, tuple)) else seen
        # The patches lie merged block by merged block, each with the picture twice (two frames).
        pixels = made["pixel_values"].reshape(high // merge, wide // merge, merge, merge, 3, config.temporal_patch_size, size, size)[:, :, :, :, :, 0]
        np.save(f"{a.out}/{name_of(path)}.pixels.npy", pixels.permute(4, 0, 2, 5, 1, 3, 6).reshape(3, high * size, wide * size).contiguous().numpy())
        np.save(f"{a.out}/{name_of(path)}.seen.npy", seen.contiguous().numpy())
        print(name_of(path), f"{wide * size}x{high * size}", tuple(seen.shape), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(run, *names, needs=()):
        sub = commands.add_parser(run.__name__)
        for name in names:
            sub.add_argument(name, nargs="+" if name in ("wavs", "sets") else None)
        sub.set_defaults(run=run, needs=needs)
        return sub

    command(ear, "out", "wavs", needs=("SOPHON_SOURCE", "SOPHON_MODEL", "SOPHON_EAR"))
    command(talker, "out", "cases", needs=("SOPHON_MODEL",)).add_argument("--device", default="cpu")
    command(conversations, "clips", "replies", "out", needs=("SOPHON_SOURCE",))
    sub = command(context, "contexts", "clips", "out", needs=("SOPHON_SOURCE", "SOPHON_MODEL", "SOPHON_EAR"))
    sub.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    sub.add_argument("--device", default="cpu")
    sub.add_argument("--new", type=int, default=48, help="at most this many tokens an answer")
    sub.add_argument("--only", default="")
    sub.add_argument("--gguf", default="")
    sub.add_argument("--force", default="")
    sub.add_argument("--layers", type=int, default=44, help="v2: so many of its 64 layers stay on the GPU")
    sub = command(thoughts, "out", "sets", needs=("SOPHON_MODEL",))
    sub.add_argument("--n", type=int, default=1000)
    command(voice, "out", "wavs", needs=("SOPHON_MODEL",))
    command(picture, "out", "wavs", needs=("SOPHON_MODEL",))
    command(turns, "url", "out", "wavs")
    a = parser.parse_args()
    missing = [name for name in a.needs if not os.environ.get(name) and not (V2 and name == "SOPHON_SOURCE")]
    if missing:
        parser.error("set " + ", ".join(missing))
    a.run(a)


if __name__ == "__main__":
    main()
