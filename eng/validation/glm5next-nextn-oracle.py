#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Independent reference of GLM-5.3 Flash's NextN (MTP) draft step on a synthetic F32 fixture.

docs/design/glm53flash-unified.md G13 / stage S5: no legacy engine builds the NextN block, so its draft step is held to this
script. It reads the fixture GGUF (InferenceWeb.Tests GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture with nextn and
float32Matrices: every matrix F32) with its own minimal GGUF reader and computes the head in float64 numpy, from the model's
definition (transformers' Glm5NextForConditionalGeneration as Magnitude's glm5next family reads it, Apache-2.0), following
neither TensorSharp's graphs nor the legacy engines:

- a head row i pairs token t_i with a conditioning row h_i (the trunk's final-normed row before it, or the head's own output of
  the step before when chained): x = eh_proj . [RMS(E[t_i]) * enorm || RMS(h_i) * hnorm];
- one plain-residual layer: x += MLA(RMS(x) * attn_norm), then x += MoE(RMS(x) * ffn_norm);
- MLA without positions, absorbed: q_a = RMS(q_a_proj a) * q_a_norm, per head q_h = (q_b q_a)_h taken into the 512-wide latent by
  attn_k_b[h]; each cell's latent c_j = RMS(kv_a_mqa a_j) * kv_a_norm is its key and its value; scores q_lat . c / sqrt(key_length_mla);
  the output per head attn_v_b[h] . context, then attn_output;
- the pooled DSA indexer over the head's own rows: key_j = LayerNorm(indexer.attn_k a_j) * w + b (eps attention.layer_norm_epsilon),
  gate_j = compressor_gate a_j; a pool of kpool consecutive cells keys sum_m key_m * softmax_m(gate_m + ape[:, m]) per channel; row i
  scores each pool complete at or before it, sum_h w_h relu(iq_h . K_pool), iq = indexer.attn_q_b q_a, w = proj a / sqrt(d * heads);
  once it sees more than top_k + kpool - 1 cells it attends its best top_k / kpool pools (ties to the lower pool) and its tail (the
  cells after its last complete pool), else every cell;
- MoE: s = sigmoid(router a), experts = top-k of s + exp_probs_b (ties to the lower id), weights s / sum * expert_weights_scale,
  SwiGLU experts with gate <= L and up in [-L, L], plus the shared expert;
- the head: hn = RMS(x) * shared_head_norm, logits = output . hn; hn is the next chained step's conditioning row.

The cases (the C# test Glm5NextRuntimeSpeculationTests.NextNDraftStepMatchesTheReference replays the same inputs): tokens from
Glm5NextGoldens.Tokens(count, seed) and conditioning rows from the fixture builder's xorshift (a normalish value of scale 1 a
float), so neither side reads the other's numbers. Case P: rows 0..P-1 are the head's history (catch-up), row P the first draft
step, row P+1 a second chained step (its conditioning row the first step's hn; the runtime chains its own). The defaults: P = 40
(both steps dense), 66 (the first dense, the second the first to select) and 103 (both select); each selecting step prints its
top-k boundary gap (the 16th and 17th pools' scores apart over the largest score), so a near-tied pool is seen before it is
compared.

Usage: python3 eng/validation/glm5next-nextn-oracle.py <fixture.gguf> <out.json> [--cases 40,66,103]
"""
import argparse
import base64
import hashlib
import json
import struct
import sys
import warnings

import numpy as np

# numpy 2.0 over macOS Accelerate raises spurious floating-point flags in matmul ("divide by zero encountered in matmul");
# every result is checked finite below instead.
warnings.filterwarnings("ignore", message=".*encountered in matmul")

# ---------------------------------------------------------------- GGUF (v2/v3, F32 tensors only)

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path):
    with open(path, "rb") as f:
        data = f.read()
    at = 0

    def take(fmt):
        nonlocal at
        size = struct.calcsize(fmt)
        value = struct.unpack_from(fmt, data, at)[0]
        at += size
        return value

    def string():
        nonlocal at
        n = take("<Q")
        s = data[at:at + n].decode("utf-8")
        at += n
        return s

    def value(t):
        if t in _SCALARS:
            return take(_SCALARS[t])
        if t == 8:
            return string()
        if t == 9:
            inner, n = take("<I"), take("<Q")
            return [value(inner) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")

    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    at = 4
    version = take("<I")
    if version not in (2, 3):
        raise ValueError(f"GGUF version {version}")
    n_tensors, n_kv = take("<Q"), take("<Q")
    meta = {}
    for _ in range(n_kv):
        key = string()
        meta[key] = value(take("<I"))
    infos = []
    for _ in range(n_tensors):
        name = string()
        dims = [take("<Q") for _ in range(take("<I"))]
        ggml_type, offset = take("<I"), take("<Q")
        infos.append((name, dims, ggml_type, offset))
    alignment = meta.get("general.alignment", 32)
    base = (at + alignment - 1) // alignment * alignment
    tensors = {}
    for name, dims, ggml_type, offset in infos:
        if ggml_type != 0:
            raise ValueError(f"{name}: type {ggml_type}; the oracle reads the F32 fixture only")
        count = int(np.prod(dims))
        array = np.frombuffer(data, dtype="<f4", count=count, offset=base + offset).astype(np.float64)
        tensors[name] = array.reshape(list(reversed(dims)))   # numpy order: outermost first (ne0 last)
    return meta, tensors, hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- the inputs both sides make

def tokens(count, seed):
    """Glm5NextGoldens.Tokens: xorshift32, id = state % 256."""
    out, state = [], seed & 0xFFFFFFFF
    for _ in range(count):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        out.append(state % 256)
    return out


def rows(count, width, seed):
    """The fixture builder's Rng(seed).Normalish(1): xorshift32, the sum of four uniforms centred, F32."""
    state = seed if seed != 0 else 0x9E3779B9
    out = np.empty(count * width, dtype=np.float32)
    for i in range(count * width):
        acc = 0.0
        for _ in range(4):
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            acc += state / 4294967296.0
        out[i] = np.float32(acc - 2.0)
    return out.reshape(count, width).astype(np.float64)


# ---------------------------------------------------------------- the head

class Head:
    def __init__(self, meta, t):
        a = meta["general.architecture"] + "."
        self.blocks = meta[a + "block_count"]
        self.nextn = meta.get(a + "nextn_predict_layers", 0)
        if self.nextn < 1:
            raise ValueError("the fixture has no NextN block")
        self.layer = self.blocks - self.nextn
        self.eps = meta[a + "attention.layer_norm_rms_epsilon"]
        self.ln_eps = meta.get(a + "attention.layer_norm_epsilon", 1e-6)
        self.heads = meta[a + "attention.head_count"]
        self.key_mla = meta[a + "attention.key_length_mla"]
        self.value_mla = meta[a + "attention.value_length_mla"]
        self.idx_heads = meta[a + "attention.indexer.head_count"]
        self.idx_dim = meta[a + "attention.indexer.key_length"]
        self.top_k = meta[a + "attention.indexer.top_k"]
        self.kpool = meta[a + "attention.indexer.kpool"]
        self.k_used = meta[a + "expert_used_count"]
        self.scale = meta.get(a + "expert_weights_scale", 1.0)
        clamp_exp = meta.get(a + "swiglu_clamp_exp", [])
        clamp_sh = meta.get(a + "swiglu_clamp_shexp", clamp_exp)
        pick = lambda v: 0.0 if not v else (v[self.layer] if self.layer < len(v) and v[self.layer] > 0 else v[0])
        self.limit_exp, self.limit_sh = pick(clamp_exp), pick(clamp_sh)
        if meta.get(a + "expert_gating_func", 2) != 2:
            raise ValueError("sigmoid routing expected")
        self.t = t
        self.p = f"blk.{self.layer}."
        self.budget = self.top_k + self.kpool - 1

    def w(self, name):
        return self.t[self.p + name]

    def rms(self, x, weight):
        return x / np.sqrt(np.mean(x * x) + self.eps) * weight

    def layer_norm(self, x, weight, bias):
        mean = x.mean()
        var = ((x - mean) ** 2).mean()
        return (x - mean) / np.sqrt(var + self.ln_eps) * weight + bias

    def head_input(self, token, h):
        e = self.t["token_embd.weight"][token]
        joined = np.concatenate([self.rms(e, self.w("nextn.enorm.weight")), self.rms(h, self.w("nextn.hnorm.weight"))])
        return self.w("nextn.eh_proj.weight") @ joined

    def cell(self, x):
        """A row's cached values: the latent (key = value) and the indexer's [key | gate]."""
        a = self.rms(x, self.w("attn_norm.weight"))
        latent = self.rms(self.w("attn_kv_a_mqa.weight") @ a, self.w("attn_kv_a_norm.weight"))
        key = self.layer_norm(self.w("indexer.attn_k.weight") @ a, self.w("indexer.k_norm.weight"), self.w("indexer.k_norm.bias"))
        gate = self.w("indexer_compressor_gate.weight") @ a
        return a, latent, key, gate

    def attend(self, a, i, latents, keys, gates):
        """Row i's attention output (its cells 0..i cached) and its selection record."""
        q_a = self.rms(self.w("attn_q_a.weight") @ a, self.w("attn_q_a_norm.weight"))
        q = (self.w("attn_q_b.weight") @ q_a).reshape(self.heads, self.key_mla)
        k_b, v_b = self.w("attn_k_b.weight"), self.w("attn_v_b.weight")          # [heads, latent, key], [heads, value, latent]
        cells = np.arange(i + 1)
        record = {"selects": i + 1 > self.budget}
        if i + 1 > self.budget:
            iq = (self.w("indexer.attn_q_b.weight") @ q_a).reshape(self.idx_heads, self.idx_dim)
            weights = (self.w("indexer.proj.weight") @ a) / np.sqrt(self.idx_dim * self.idx_heads)
            ape = self.w("indexer_compressor_ape.weight")                            # [kpool, dim]
            complete = (i + 1) // self.kpool
            scores = np.empty(complete)
            for m in range(complete):
                members = range(m * self.kpool, (m + 1) * self.kpool)
                g = np.stack([gates[c] + ape[s] for s, c in enumerate(members)])     # [kpool, dim]
                g = np.exp(g - g.max(axis=0))
                g /= g.sum(axis=0)
                pooled = (np.stack([keys[c] for c in members]) * g).sum(axis=0)
                scores[m] = float((weights * np.maximum(iq @ pooled, 0.0)).sum())
            keep = min(complete, self.top_k // self.kpool)
            order = sorted(range(complete), key=lambda m: (-scores[m], m))
            picked = sorted(order[:keep])
            tail = list(range(complete * self.kpool, i + 1))
            cells = np.array([c for m in picked for c in range(m * self.kpool, (m + 1) * self.kpool)] + tail)
            ranked = sorted(scores, reverse=True)
            record.update(picked=picked, tail=tail,
                          boundary_gap=None if keep >= complete else float(ranked[keep - 1] - ranked[keep]),
                          boundary_scale=float(max(abs(v) for v in ranked)) if complete else 0.0)
        c = np.stack([latents[j] for j in cells])                                     # [cells, latent]
        out = []
        for h in range(self.heads):
            q_lat = k_b[h] @ q[h]
            s = c @ q_lat / np.sqrt(self.key_mla)
            p = np.exp(s - s.max())
            p /= p.sum()
            out.append(v_b[h] @ (p @ c))
        return self.w("attn_output.weight") @ np.concatenate(out), record

    def swiglu(self, gate, up, limit):
        if limit > 0:
            gate = np.minimum(gate, limit)
            up = np.clip(up, -limit, limit)
        return gate / (1.0 + np.exp(-gate)) * up

    def moe(self, f):
        s = 1.0 / (1.0 + np.exp(-(self.w("ffn_gate_inp.weight") @ f)))
        ranked = s + self.w("exp_probs_b.bias")
        experts = sorted(range(len(s)), key=lambda e: (-ranked[e], e))[: self.k_used]
        weights = np.array([s[e] for e in experts])
        weights = weights / max(weights.sum(), 6.103515625e-5) * self.scale
        gate, up, down = self.w("ffn_gate_exps.weight"), self.w("ffn_up_exps.weight"), self.w("ffn_down_exps.weight")
        y = np.zeros_like(f)
        for wt, e in zip(weights, experts):
            y += wt * (down[e] @ self.swiglu(gate[e] @ f, up[e] @ f, self.limit_exp))
        y += self.w("ffn_down_shexp.weight") @ self.swiglu(self.w("ffn_gate_shexp.weight") @ f, self.w("ffn_up_shexp.weight") @ f,
                                                           self.limit_sh)
        return y, experts

    def run(self, toks, conditioning, steps):
        """Rows 0..len(toks)-steps-1 from their conditioning rows (the catch-up), then `steps` chained steps: the first step's
        conditioning row is the last given one, a later step's the step before's hn. Returns per step its logits, hn, routes
        and selection."""
        latents, keys, gates, results = [], [], [], []
        history = len(toks) - steps
        for i in range(history):
            x = self.head_input(toks[i], conditioning[i])
            _, latent, key, gate = self.cell(x)
            latents.append(latent), keys.append(key), gates.append(gate)
        h = conditioning[history]
        for step in range(steps):
            i = history + step
            x = self.head_input(toks[i], h)
            a, latent, key, gate = self.cell(x)
            latents.append(latent), keys.append(key), gates.append(gate)
            o, record = self.attend(a, i, latents, keys, gates)
            x = x + o
            y, experts = self.moe(self.rms(x, self.w("ffn_norm.weight")))
            x = x + y
            hn = self.rms(x, self.w("nextn.shared_head_norm.weight"))
            logits = self.t["output.weight"] @ hn
            if not (np.isfinite(logits).all() and np.isfinite(hn).all()):
                raise ArithmeticError(f"row {i}: a non-finite value")
            results.append({"position": i, "logits": logits, "hidden": hn, "experts": experts, "selection": record})
            h = hn
        return results


def floats(values):
    return base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode("ascii")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fixture")
    ap.add_argument("out")
    ap.add_argument("--cases", default="40,66,103",
                    help="draft step positions P (rows 0..P-1 are the history): dense, crossing the budget, selecting")
    ap.add_argument("--token-seed", type=lambda v: int(v, 0), default=0x5BD1E995)
    ap.add_argument("--row-seed", type=lambda v: int(v, 0), default=0xC2B2AE35)
    args = ap.parse_args()

    meta, t, sha = read_gguf(args.fixture)
    head = Head(meta, t)
    hidden = t["token_embd.weight"].shape[1]
    cases = []
    for p in (int(v) for v in args.cases.split(",")):
        toks = tokens(p + 2, args.token_seed)
        cond = rows(p + 1, hidden, args.row_seed)
        steps = head.run(toks, cond, 2)
        for s in steps:
            top = np.argsort(-s["logits"], kind="stable")[:2]
            sel = s["selection"]
            gap = sel.get("boundary_gap")
            print(f"P={p} step at {s['position']}: argmax {int(top[0])} (margin {s['logits'][top[0]] - s['logits'][top[1]]:.4g}), "
                  f"experts {s['experts']}, selects {sel['selects']}"
                  + (f", picked {len(sel['picked'])} pools, top-k boundary gap "
                     + ("none" if gap is None else f"{gap / max(sel['boundary_scale'], 1e-30):.3g} of the largest score") if sel["selects"] else ""),
                  file=sys.stderr)
        cases.append({
            "history": p,
            "tokens": toks,
            "steps": [{
                "position": s["position"],
                "logits": floats(s["logits"]),
                "hidden": floats(s["hidden"]),
                "experts": s["experts"],
                "selects": s["selection"]["selects"],
                "picked": s["selection"].get("picked"),
                "boundaryGap": s["selection"].get("boundary_gap"),
                "boundaryScale": s["selection"].get("boundary_scale"),
            } for s in steps],
        })
    out = {
        "tool": "eng/validation/glm5next-nextn-oracle.py",
        "fixture": "g5n-mtp-f32",
        "fixtureSha256": sha,
        "precision": "float64 over the fixture's F32 weights",
        "tokenSeed": args.token_seed,
        "rowSeed": args.row_seed,
        "rowScale": 1.0,
        "cases": cases,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {args.out} ({len(cases)} cases; fixture sha256 {sha})", file=sys.stderr)


if __name__ == "__main__":
    main()
