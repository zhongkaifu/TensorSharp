#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Ask a realtime server spoken questions, each in a conversation of its own, and keep the replies and their times.

usage: spoken-questions.py URL OUT_DIR (CLIP... | --set DIR [--n N] | --tools function-questions.json) [--reference] [--par P] [--repeat R] [--language L] [--tools FILE] [--before FILE] [--brief]

Every question is streamed in real time, 20 ms of microphone at a time, with a quiet room after it, as a client with a
microphone does. CLIP is a mono WAV file; the session names --language, or the one that a clip's name begins with (zh_, en_), or none. --set is a folder with metadata.jsonl and the files it names (Big Bench Audio's
layout), of which --n picks the subset that the project's own bba_realtime.py picks. --reference speaks the protocol of the
project's own gateway, else OpenAI's realtime protocol. --tools gives the model functions: a JSON list as the protocol declares
them, each with the "result" that every call of it gets (one that names an argument in braces has it filled in; after a function
without one the question is over).
function-questions.json has some, and questions for them, which are asked where no others are given: the server's own
/v1/audio/speech speaks them first, into OUT_DIR/questions. --before is a conversation that each question goes on from: a JSON list of the
items that the protocol's conversation.item.create takes. --brief hangs up at the first sound after the question: enough to know when, and how often, the server took it to be over.

OUT_DIR gets a WAV for each reply and replies.jsonl, a line for each question:
  first   seconds from the last word of the question to the first sample of the reply that was kept
  waits   how long a player that starts with the first sample would have stood still, in all, and `most` at once; `stalls` has each of them
          with the seconds of the reply that were heard before it
  replies how many replies were begun: more than one means that a pause in the question was taken for its end
  broken  how many seconds of such a reply could be heard before the question went on over it
  calls   the functions it called, each with its arguments and when, and `answer`: the first sound after the last result
The last lines on standard output are the medians.
"""
import argparse, asyncio, base64, json, os, random, re, statistics, time, urllib.request, wave
import numpy as np, websockets

ap = argparse.ArgumentParser(); ap.add_argument('url'); ap.add_argument('out'); ap.add_argument('clips', nargs='*')
ap.add_argument('--set', dest='folder'); ap.add_argument('--n', type=int, default=0); ap.add_argument('--par', type=int, default=1); ap.add_argument('--repeat', type=int, default=1)
ap.add_argument('--reference', action='store_true'); ap.add_argument('--language'); ap.add_argument('--session', default='{}', help='JSON merged into the session')
ap.add_argument('--timeout', type=float, default=240); ap.add_argument('--tools'); ap.add_argument('--before'); ap.add_argument('--brief', action='store_true')
A = ap.parse_args(); RATE, STEP = 16000, 320; TOOLS = json.load(open(A.tools, encoding='utf-8')) if A.tools else []
BEFORE = json.load(open(A.before, encoding='utf-8')) if A.before else []
QUESTIONS = TOOLS['questions'] if isinstance(TOOLS, dict) else []
if isinstance(TOOLS, dict): TOOLS = TOOLS['functions']
SILENT = [tool['name'] for tool in TOOLS if 'result' not in tool]

def read(path):
    if path.endswith('.wav'):
        with wave.open(path) as w: a, rate = np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, w.getnchannels()).mean(1) / 32768, w.getframerate()
    else:
        import soundfile
        a, rate = soundfile.read(path, dtype='float32', always_2d=True); a = a.mean(1)
    if rate != RATE: n = round(len(a) * RATE / rate); a = np.fft.irfft(np.fft.rfft(a)[:n // 2 + 1], n) * n / len(a)
    return a.astype(np.float32)

def last_word(a):
    """Where the speech ends: the last 20 ms that are not 35 dB below the loudest."""
    f = a[:len(a) // STEP * STEP].reshape(-1, STEP); e = np.sqrt((f ** 2).mean(1)); loud = np.nonzero(e > max(e.max() * 10 ** (-35 / 20), 1e-4))[0]
    return (loud[-1] + 1) * STEP / RATE if len(loud) else len(a) / RATE

def spoken():
    server = re.sub('^ws', 'http', A.url).split('/v1/')[0]; folder = os.path.join(A.out, 'questions'); os.makedirs(folder, exist_ok=True); rows = []
    with urllib.request.urlopen(server + '/v1/models') as r: model = json.load(r)['data'][0]['id']
    for q in QUESTIONS:
        path = os.path.join(folder, q['id'] + '.wav'); rows.append(dict(id=q['id'], path=path))
        if os.path.exists(path): continue
        body = json.dumps(dict(model=model, input=q['text'], voice='chelsie', response_format='wav', language=q['id'][:2])).encode()
        with urllib.request.urlopen(urllib.request.Request(server + '/v1/audio/speech', body, {'Content-Type': 'application/json'})) as r, open(path, 'wb') as f: f.write(r.read())
    return rows

def questions():
    if QUESTIONS and not A.clips and not A.folder: return spoken()
    if not A.folder: return [dict(id=os.path.splitext(os.path.basename(c))[0], path=c) for c in A.clips]
    rows = [json.loads(line) for line in open(os.path.join(A.folder, 'metadata.jsonl'))]
    if 0 < A.n < len(rows): rows = sorted(random.Random(5).sample(rows, A.n), key=lambda m: m['id'])
    return [dict(id=f"bba_{m['id']}", path=os.path.join(A.folder, m['file_name']), reference=m['official_answer'], category=m['category']) for m in rows]

def session(language):
    if A.reference:
        s = dict(modalities=['audio', 'text'], input_audio_format='pcm_f32le', output_audio_format='pcm16', turn_detection=dict(type='server_vad'),
                 extra_body=dict(auto_response=True, thought_events=True, **(dict(language=language) if language else {})))
    else:
        pcm = dict(type='audio/pcm', rate=24000)
        s = dict(type='realtime', output_modalities=['audio'], audio=dict(input=dict(format=pcm, turn_detection=dict(type='semantic_vad')), output=dict(format=pcm, **(dict(language=language) if language else {}))))
    if TOOLS: s['tools'] = [{k: v for k, v in tool.items() if k != 'result'} for tool in TOOLS]
    s.update(json.loads(A.session)); return s

def result_of(name, arguments):
    try: given = json.loads(arguments)
    except ValueError: return 'error: the arguments are not JSON'
    text = next((tool['result'] for tool in TOOLS if tool['name'] == name), 'error: no such function')
    for k, v in given.items(): text = text.replace('{' + k + '}', str(v))
    return text

def frame(x):
    if A.reference: return dict(audio=base64.b64encode(x.astype('<f4').tobytes()).decode(), format='pcm_f32le', sample_rate_hz=RATE)
    up = np.interp(np.arange(STEP * 3 // 2) / 1.5, np.arange(STEP), x)
    return dict(audio=base64.b64encode((np.clip(up, -1, 1) * 32767).astype('<i2').tobytes()).decode())

async def ask(q, turn):
    a = read(q['path']); said = last_word(a); a = np.pad(a, (0, -len(a) % STEP)); rng = np.random.default_rng(turn)
    language = A.language or next((code for code, names in dict(en=('bba_', 'en_'), zh=('zh_',)).items() if q['id'].startswith(names)), None)
    text, thought, sound, times, events, ended = '', '', [], [], [], None; begun, broken = 0, 0.0; calls, due, told = [], [], None
    async with websockets.connect(A.url, max_size=None, additional_headers=dict(Authorization='Bearer none')) as ws:
        await ws.send(json.dumps(dict(type='session.update', session=session(language))))
        for item in BEFORE: await ws.send(json.dumps(dict(type='conversation.item.create', item=item)))
        t0 = time.monotonic()
        async def listen():
            nonlocal text, thought, sound, times, begun, broken, ended, due, told
            async for m in ws:
                e = json.loads(m); kind = e['type']; t = time.monotonic() - t0
                if kind == 'response.created':                                                                    # what was cut off is not the reply
                    if told is None:
                        if times and ended is None: broken += min(t - times[0][0], sum(seconds for _, seconds in times))
                        begun += 1; text = ''; sound = []; times = []; calls.clear()
                    ended = None
                elif kind == 'response.output_audio.delta': pcm = np.frombuffer(base64.b64decode(e['delta']), '<i2'); sound.append(pcm); times.append((t, len(pcm) / 24000))
                elif kind in ('response.output_text.delta', 'response.output_audio_transcript.delta'): text += e.get('delta') or ''
                elif kind == 'thought.delta': thought += e.get('delta') or ''
                elif kind == 'response.output_item.done' and e['item'].get('type') == 'function_call':
                    call = e['item']; calls.append(dict(name=call['name'], arguments=call['arguments'], at=round(t - said, 2)))
                    if call['name'] not in SILENT: due.append(call)
                elif kind == 'error': events.append((round(t - said, 2), 'error', str(e.get('error'))[:200]))
                if kind in ('response.created', 'response.done'):
                    status = (e.get('response') or {}).get('status'); events.append((round(t - said, 2), kind, status))
                    if kind == 'response.done' and status == 'completed' and due:
                        for call in due:
                            await ws.send(json.dumps(dict(type='conversation.item.create', item=dict(type='function_call_output', call_id=call['call_id'], output=result_of(call['name'], call['arguments'])))))
                        due = []; told = time.monotonic() - t0
                        if not A.reference: await ws.send(json.dumps(dict(type='response.create')))
                    elif kind == 'response.done' and status == 'completed': ended = t
        reader = asyncio.create_task(listen()); n = 0; k = 0
        while time.monotonic() - t0 < len(a) / RATE + A.timeout:
            x = a[k:k + STEP] if k < len(a) else np.zeros(STEP, np.float32); x = x + rng.normal(0, 1e-4, STEP).astype(np.float32); k += STEP; n += 1
            await ws.send(json.dumps(dict(type='input_audio_buffer.append', **frame(x))))
            if k > len(a) and ended is not None and ended > said and time.monotonic() - t0 > ended + 1.5 or reader.done(): break    # a reply to its first words alone is not the last
            if A.brief and k > len(a) and times and times[0][0] > said: break
            await asyncio.sleep(max(0, t0 + n * STEP / RATE - time.monotonic()))
        reader.cancel()
    pcm = np.concatenate(sound) if sound else np.zeros(0, '<i2'); name = f"{q['id']}.{turn}.wav" if A.repeat > 1 else f"{q['id']}.wav"
    with wave.open(os.path.join(A.out, name), 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm.astype('<i2').tobytes())
    waits, most, end, heard, stalls = 0.0, 0.0, None, 0.0, []
    for t, seconds in times:
        if end is not None and t > end: waits += t - end; most = max(most, t - end); stalls.append((round(heard, 2), round(t - end, 3)))
        end = max(end or t, t) + seconds; heard += seconds
    return dict(id=q['id'], turn=turn, **{k: q[k] for k in ('reference', 'category') if k in q}, text=text.strip(), thought=thought.strip(), wav=name, question=round(said, 2),
                first=round(times[0][0] - said, 3) if times else None, done=round(ended - said, 3) if ended else None, seconds=round(len(pcm) / 24000, 2),
                waits=round(waits, 3), most=round(most, 3), stalls=stalls, replies=begun, broken=round(broken, 2), events=events[:16],
                **(dict(calls=calls, answer=next((round(t - said, 2) for t, _ in times if told is not None and t > told), None)) if TOOLS else {}))

async def main():
    os.makedirs(A.out, exist_ok=True); path = os.path.join(A.out, 'replies.jsonl'); rows = []
    work = [(q, r) for r in range(A.repeat) for q in questions()]; print(len(work), 'questions,', A.par, 'at once', flush=True); left = iter(work)
    async def worker():
        for q, r in left:
            try: row = await asyncio.wait_for(ask(q, r), A.timeout + 120)
            except Exception as ex: row = dict(id=q['id'], turn=r, text='', error=repr(ex)[:300])
            rows.append(row); open(path, 'a').write(json.dumps(row, ensure_ascii=False) + '\n')
            print(f"{row['id']} first {row.get('first')} s, {row.get('seconds')} s of speech, waits {row.get('waits')}, {row.get('replies')} begun: {row['text'][:90]!r}{row.get('error', '')}", flush=True)
    await asyncio.gather(*[worker() for _ in range(A.par)])
    first = sorted(r['first'] for r in rows if r.get('first') is not None); p90 = first[min(len(first) - 1, int(len(first) * 0.9))] if first else None
    if first: print(f"first sound: median {statistics.median(first):.2f} s, 90 % within {p90:.2f} s, least {first[0]:.2f}, most {first[-1]:.2f} ({len(first)} of {len(rows)})")
    if TOOLS: print(f"{sum(bool(r.get('calls')) for r in rows)} questions had a function called for them, {sum(len(r.get('calls') or []) for r in rows)} calls in all")
    print(f"a player stood still in {sum((r.get('most') or 0) > 0.05 for r in rows)} replies, {sum(r.get('waits') or 0 for r in rows):.1f} s in all; "
          f"{sum((r.get('replies') or 0) > 1 for r in rows)} questions had more than one reply begun, {sum((r.get('broken') or 0) > 0 for r in rows)} were heard "
          f"before the question went on; {sum(not r['text'] for r in rows)} had none", flush=True)
asyncio.run(main())
