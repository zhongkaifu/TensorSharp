#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""A multi-turn MiniMax-H3-Image edit sequence against a running TensorSharp.Server.Host, for the text encoder's
picture-row cache (docs/models/minimax-h3-image.md, Repeated pictures).

    text_prefix_bench.py URL OUTDIR INPUTS [--reuse-text-encoder-kv] [--extra TAG=PROMPT ...]

INPUTS holds the sticker edit's files: 01-base-sticker.png, 02-gift-reference.png, 03-cyan-light-reference.png (the
pictures), 04-lighting-edit-mask.png, 05-matched-lighting-matte.png and prompt.txt. The turns, every one a masked edit of
the three pictures (crop, padding 64, the source's size kept):

    t1-cold       prompt.txt, seed 0      (the server's first edit: the text encoder runs whole and keeps the rows)
    t2-reseed     prompt.txt, seed 1      (the conditioning memo: no text encoder)
    t3-newprompt  the reworded prompt, 0  (the picture rows reused, the prompt's computed)
    t4-repeat     prompt.txt, seed 0      (the conditioning memo again; equals t1)
    TAG           each --extra prompt, seed 0

--reuse-text-encoder-kv sends the request field reuseTextEncoderKv with every turn. Prints one JSON row a turn (the
pipeline's seconds, the wall time, the PNG's sha256 prefix) and writes rows.json and each PNG to OUTDIR. Start the server
with TS_H3_TE_PREFIX_VERIFY=1 to have each reusing encode compared with a fresh one in its log.
"""
import argparse, hashlib, json, os, secrets, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('url')
ap.add_argument('out')
ap.add_argument('inputs')
ap.add_argument('--reuse-text-encoder-kv', action='store_true')
ap.add_argument('--extra', action='append', default=[], metavar='TAG=PROMPT')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def req(route, data=None, binary=False, content='application/json'):
    if data is not None and not isinstance(data, (bytes, bytearray)):
        data = json.dumps(data).encode()
    with opener.open(urllib.request.Request(a.url + route, data, {'Content-Type': content}), timeout=3600) as r:
        payload = r.read()
    return payload if binary else json.loads(payload)


def upload(name):
    b = secrets.token_hex(16)
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n').encode() \
        + open(os.path.join(a.inputs, name), 'rb').read() + f'\r\n--{b}--\r\n'.encode()
    return req('/api/upload', body, content='multipart/form-data; boundary=' + b)['file']


pics = [upload(n) for n in ('01-base-sticker.png', '02-gift-reference.png', '03-cyan-light-reference.png')]
mask, matte = upload('04-lighting-edit-mask.png'), upload('05-matched-lighting-matte.png')
prompt = open(os.path.join(a.inputs, 'prompt.txt')).read().strip()
reworded = prompt.replace('blue gift and gold ribbon', 'red gift box with a silver ribbon')
base = dict(imagePaths=pics, maskPath=mask, maskForegroundMattePath=matte, maskMode='grayscale', maskFeather=0, maskCrop=True,
            maskCropPadding=64, keepSourceSize=True)
if a.reuse_text_encoder_kv:
    base['reuseTextEncoderKv'] = True
turns = [('t1-cold', 0, prompt), ('t2-reseed', 1, prompt), ('t3-newprompt', 0, reworded), ('t4-repeat', 0, prompt)]
for extra in a.extra:
    tag, _, text = extra.partition('=')
    turns.append((tag, 0, text))
rows = []
for tag, seed, text in turns:
    t = time.monotonic()
    answer = req('/api/image-edit', dict(base, seed=seed, prompt=text))
    wall = time.monotonic() - t
    assert answer.get('ok'), answer
    png = req(answer['url'], binary=True)
    open(os.path.join(a.out, tag + '.png'), 'wb').write(png)
    row = dict(tag=tag, pipeline_s=answer.get('elapsedSeconds'), wall_s=round(wall, 2), sha=hashlib.sha256(png).hexdigest()[:16])
    rows.append(row)
    print(json.dumps(row), flush=True)
json.dump(rows, open(os.path.join(a.out, 'rows.json'), 'w'), indent=1)
