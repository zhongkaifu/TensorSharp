// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Holds calls on the chat page: says what a script has it say, waits for what the voice and the agent do, and writes down what happened when.
// See README.md.
//   node eng/voice/call.mjs --url http://127.0.0.1:5000 --script calls.json --output artifacts/calls [--only NAME,NAME] [--shots] [--sound] [--browser webkit]
//   node eng/voice/call.mjs --browser app --app TensorAgent.app --home FOLDER --model CATALOG-ID --script calls.json --output artifacts/calls
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { openPage, options } from './browser.mjs';

const { url = 'http://127.0.0.1:5000', script, output = 'artifacts/calls', browser = 'chrome', chrome, only, shots, sound, width = 1280, height = 900, times = 1, silence = 15, cookie, app, home, model, aloud } = options(process.argv.slice(2));
if (!script) throw new Error('--script: the calls to hold');
mkdirSync(output, { recursive: true });

/** In the page, before its own scripts: writes down what goes over the call's connection, what the bar shows, and the agent's turns. */
function watch() {
  const log = [], since = performance.now(), now = () => Math.round(performance.now() - since) / 1000, note = (what, more) => log.push([now(), what, more]);
  const voice = { id: null }; // what the loudspeaker has of it
  /** The loudspeaker is given a piece of an item, and has run dry or not. (The page's own player waits until it has `enough` seconds; for an app the page does that itself.) */
  const plays = (id, samples, rate, enough) => {
    if (!samples.length) return;
    const at = performance.now() / 1000, edge = Math.round(0.04 * rate), loud = part => +part.reduce((most, v) => Math.max(most, Math.abs(v)), 0).toFixed(3);
    if (id !== voice.id) Object.assign(voice, { id, over: -1, held: 0, seconds: 0, loud: 0, next: 0, dry: [] });
    if (at > voice.over) {
      if (!voice.held) voice.next = loud(samples.subarray(0, edge));
      voice.held += samples.length / rate;
      if (voice.held >= enough) {
        if (voice.over >= 0) voice.dry.push([+voice.seconds.toFixed(2), +(at - voice.over).toFixed(3), Math.min(voice.loud, voice.next)]);
        voice.over = at + voice.held; voice.seconds += voice.held; voice.held = 0;
      }
    } else { voice.over += samples.length / rate; voice.seconds += samples.length / rate; }
    voice.loud = loud(samples.subarray(-edge));
  };
  const tasks = []; // when the voice asked the agent for something that has not reached it yet
  let handed = -9; // when it got the last one (the bar shows it a moment later)
  window.__call = {
    log, note,
    /** How many of the voice's tasks the agent has not got. */
    lost: () => tasks.length,
    /** What the microphone has sent, and what has come of the voice: each piece with the time. */
    sound: { user: [], voice: [], cuts: [] },
    /** Nobody has spoken for so long, nor (`agent`) does the agent work, or is about to: a task that it did not get within 15 seconds is lost. */
    quiet(seconds, agent) {
      const bar = document.querySelector('.ts-call'), last = log.findLast(e => e[1] === 'state');
      return !bar || !!last && ['listening', 'muted'].includes(last[2]) && now() - last[0] > seconds
        && (!agent || bar.querySelector('.ts-call-work').hidden && now() - handed > 1 && !(tasks.length && now() - tasks.at(-1) < 15));
    },
  };
  const Real = window.WebSocket;
  window.WebSocket = class extends Real {
    constructor(...given) {
      super(...given);
      this.sounds = /\/sound/.test(given[0]); // (An app's microphone and loudspeaker.)
      if (!/\/realtime/.test(given[0])) return;
      this.logged = true;
      const heard = new Map(); // by item: when it began, how many seconds of it have come, how long a player has had nothing of it to play
      const words = new Map();
      this.addEventListener('message', ({ data }) => {
        const event = JSON.parse(data), { type } = event;
        if (type === 'response.output_audio.delta') {
          const at = performance.now() / 1000, { sound } = window.__call;
          sound.voice.push([at, event.item_id, event.delta]);
          voice.comes = event.item_id;
          if (!heard.has(event.item_id)) { heard.set(event.item_id, { began: at, seconds: 0, still: 0, longest: 0, stands: [] }); note('< first audio', event.item_id); }
          const item = heard.get(event.item_id);
          const silence = Math.max(0, at - item.began - item.seconds - item.still);
          item.still += silence;
          item.longest = Math.max(item.longest, silence);
          // Where it is loud on both sides of that, it was within a word.
          const samples = new Int16Array(Uint8Array.from(atob(event.delta), c => c.charCodeAt(0)).buffer), edge = 960;
          const loud = part => +(part.reduce((most, sample) => Math.max(most, Math.abs(sample)), 0) / 32768).toFixed(3);
          if (silence > 0.02) item.stands.push([+item.seconds.toFixed(2), +silence.toFixed(2), Math.min(item.loud ?? 0, loud(samples.subarray(0, edge)))]);
          item.loud = loud(samples.subarray(-edge));
          item.seconds += event.delta.length * 0.75 / 48000;
          return;
        }
        if (type === 'response.output_audio_transcript.delta') words.set(event.item_id, (words.get(event.item_id) ?? '') + event.delta);
        if (type === 'response.output_audio.done' && heard.has(event.item_id)) {
          const { seconds, still, longest, stands } = heard.get(event.item_id);
          const usual = [...words.get(event.item_id) ?? ''].reduce((sum, c) => sum + (c > '\u2e80' ? 0.22 : 0.065), 0);
          // (still: how long a player that plays each piece as it comes has had nothing. dry: how long the real one had.)
          note('< all audio', { seconds: +seconds.toFixed(2), usual: +usual.toFixed(2), still: +still.toFixed(2), longest: +longest.toFixed(2), stands, dry: voice.id === event.item_id ? voice.dry : null });
          return;
        }
        if (type === 'response.function_call_arguments.done' && event.name === 'ask_agent' && /"request"\s*:\s*"\s*[^\s"]/.test(event.arguments)) tasks.push(now());
        if (type === 'conversation.item.input_audio_transcription.delta') { // (The first of them come while the user still speaks.)
          words.set(event.item_id, (words.get(event.item_id) ?? '') + event.delta);
          note('< words', words.get(event.item_id));
          return;
        }
        if (/\.delta$|input_audio_buffer\.committed|content_part|output_item\.done|item\.done|output_audio\.done|rate_limits/.test(type)) return;
        note('< ' + type, event.transcript ?? event.arguments ?? (event.error && event.error.message) ?? (event.response && { status: event.response.status, why: event.response.status_details }) ?? (event.item && event.item.type) ?? null);
      });
      this.addEventListener('close', ({ code, reason }) => note('closed', { code, reason }));
    }
    send(data) {
      if (this.sounds && typeof data !== 'string') plays(voice.comes, Float32Array.from(new Int16Array(data), v => v / 32768), 24000, 0);
      if (!this.logged) { super.send(data); return; }
      const event = JSON.parse(data);
      const { sound } = window.__call;
      if (event.type === 'input_audio_buffer.append') sound.user.push([performance.now() / 1000, event.audio]);
      if (event.type === 'conversation.item.truncate') sound.cuts.push([event.item_id, event.audio_end_ms]);
      if (event.type !== 'input_audio_buffer.append') note('> ' + event.type, event.item ? event.item.output ?? event.item.content ?? event.item.type : event.audio_end_ms ?? null);
      super.send(data);
    }
  };
  const Player = window.AudioWorkletNode;
  if (Player) window.AudioWorkletNode = class extends Player {
    constructor(context, name, more) {
      super(context, name, more);
      if (name !== 'ts-play') return;
      const post = this.port.postMessage.bind(this.port);
      this.port.postMessage = message => { if (message.samples) plays(message.id, message.samples, context.sampleRate, 0.12); post(message); };
    }
  };
  const real = window.fetch;
  window.fetch = async (address, given) => {
    const where = String(address.url || address).replace(location.origin, ''), chat = where === '/api/chat';
    if (chat) { tasks.shift(); handed = now(); note('agent begins', JSON.parse(given.body).messages.at(-1).content); }
    const response = await real(address, given);
    if (where === '/api/chat/add') response.clone().json().then(({ read }) => { if (read) tasks.shift(); note('agent told', read); });
    if (!chat) return response;
    const [mine, theirs] = response.body.tee();
    (async () => {
      const reader = mine.getReader(), decoder = new TextDecoder(); let text = '', answer = '';
      try {
        for (let part; !(part = await reader.read()).done;) {
          text += decoder.decode(part.value, { stream: true });
          const lines = text.split('\n'); text = lines.pop();
          for (const line of lines) if (line.startsWith('data: ')) {
            const frame = JSON.parse(line.slice(6));
            if (frame.token) answer += frame.token;
            if (typeof frame.replace === 'string') answer = frame.replace;
            const tool = frame.skillInvocation || frame.toolInvocation || frame.skill_invocation;
            if (tool || frame.tool || frame.skill) note('agent does', tool || frame.tool || frame.skill);
            if (frame.error) note('agent error', frame.error);
            if (frame.done) note('agent stats', { tokens: frame.tokenCount, seconds: frame.elapsed, prompt: frame.promptTokens, reused: frame.kvReusedTokens });
          }
        }
      } catch (e) { note('agent aborted', String(e)); }
      note('agent ends', answer);
    })();
    return new Response(theirs, { status: response.status, headers: response.headers });
  };
  new MutationObserver(changes => { for (const { target } of changes) if (target.classList.contains('ts-call')) note('state', target.dataset.state); })
    .observe(document, { subtree: true, attributes: true, attributeFilter: ['data-state'] });
}

/** What the two pages call their parts: the server's, and the app's. */
const PAGES = {
  server: { phone: '#call-pill', box: '#message-input', send: '#btn-send', attached: '#attachments', history: 'chatHistory' },
  app: { phone: '#call', box: '#text', send: '#send', attached: '#chips', history: 'null' },
};

const calls = JSON.parse(readFileSync(script, 'utf8')), folder = path.dirname(script), wanted = only && String(only).split(',');
const results = [];
for (const call of calls.filter(c => !wanted || wanted.includes(c.name))) for (let time = 0; time < +times; time++) results.push(await hold(call, time));
writeFileSync(path.join(output, 'results.json'), JSON.stringify(results, null, 1));
if (browser === 'app') process.exit();

/** The call as a WAV file: the user on the left, the voice on the right, each word where the user hears it. */
function recording({ user, voice, cuts }) {
  const RATE = 24000, pcm = text => Buffer.from(text, 'base64'), said = {}, most = Object.fromEntries(cuts.map(([item, ms]) => [item, 24 * ms]));
  // (The microphone gives a piece once it is over.)
  const from = Math.min(user.length ? user[0][0] - pcm(user[0][1]).length / 2 / RATE : Infinity, voice.length ? voice[0][0] : Infinity);
  const mine = [], parts = [];
  let heard = 0, end = 0;
  for (const [time, audio] of user) {
    const piece = pcm(audio), at = Math.round((time - from) * RATE) - piece.length / 2;
    // (It comes a little early or late. After more than that the microphone was off.)
    if (at - heard > RATE / 2) heard = at;
    mine.push([heard, piece]);
    heard += piece.length / 2;
  }
  for (const [time, item, delta] of voice) {
    const piece = pcm(delta), before = said[item] || 0, count = Math.min(piece.length / 2, (most[item] ?? Infinity) - before);
    said[item] = before + piece.length / 2;
    if (count <= 0) continue;
    const at = Math.max(end, Math.round((time - from) * RATE));
    parts.push([at, piece.subarray(0, 2 * count)]);
    end = at + count;
  }
  const length = Math.max(heard, end), file = Buffer.alloc(44 + 4 * length);
  file.write('RIFF', 0); file.writeUInt32LE(36 + 4 * length, 4); file.write('WAVEfmt ', 8); file.writeUInt32LE(16, 16); file.writeUInt16LE(1, 20); file.writeUInt16LE(2, 22);
  file.writeUInt32LE(24000, 24); file.writeUInt32LE(96000, 28); file.writeUInt16LE(4, 32); file.writeUInt16LE(16, 34); file.write('data', 36); file.writeUInt32LE(4 * length, 40);
  for (const [side, pieces] of [[0, mine], [2, parts]])
    for (const [at, piece] of pieces) for (let i = 0; i < piece.length / 2; i++) file.writeInt16LE(piece.readInt16LE(2 * i), 44 + side + 4 * (at + i));
  return file;
}

async function hold({ name, steps }, time) {
  const id = +times > 1 ? `${name}-${time}` : name;
  const page = await openPage(url, { browser, chrome, app, home, model, aloud, says: path.join(output, 'app.log'), width: +width, height: +height, before: watch, cookies: cookie ? [JSON.parse(cookie)] : [] });
  const problems = [], log = () => page.run(() => window.__call.log);
  const shot = async what => { if (shots) await page.screenshot(path.join(output, `${id}-${what}.png`)); };
  const quiet = (seconds, agent = false) => `window.__call.quiet(${seconds}, ${agent})`;
  const parts = PAGES[await page.run(`document.querySelector('#callbar') ? 'app' : 'server'`)];
  try {
    await page.until(`(() => { const phone = document.querySelector('${parts.phone}'); return phone && getComputedStyle(phone).display !== 'none'; })()`, 30, 'the button for a call');
    await page.click(parts.phone);
    await page.until(quiet(0), 30, 'the call to be connected');
    let step = 0;
    for (const { say, wait, seconds = 120, pause, attach, type, hangup, shot: picture, settle = 0.8 } of steps) {
      step++;
      if (say) {
        const length = await page.say(path.join(folder, say));
        await page.run((clip, seconds) => { window.__call.note('user speaks', clip); setTimeout(() => window.__call.note('user ends', clip), 1000 * seconds); }, say, length);
        await new Promise(resolve => setTimeout(resolve, 1000 * length + 50));
      }
      if (pause) await new Promise(resolve => setTimeout(resolve, 1000 * pause));
      if (attach) {
        await page.run((bytes, name, type) => {
          const input = document.querySelector('#file-input'), files = new DataTransfer();
          files.items.add(new File([Uint8Array.from(atob(bytes), c => c.charCodeAt(0))], name, { type }));
          input.files = files.files; input.dispatchEvent(new Event('change'));
        }, readFileSync(path.join(folder, attach)).toString('base64'), path.basename(attach), { '.png': 'image/png', '.jpg': 'image/jpeg' }[path.extname(attach)] ?? 'text/plain');
        await page.until(`document.querySelector('${parts.attached}').children.length`, 30, 'the page to take ' + attach);
      }
      if (type) await page.run((text, box, send) => {
        window.__call.note('user types', text);
        const field = document.querySelector(box);
        field.value = text; field.dispatchEvent(new Event('input'));
        document.querySelector(send).click();
      }, type, parts.box, parts.send);
      if (wait === 'speaking') await page.until(`document.querySelector('.ts-call').dataset.state === 'speaking'`, seconds, 'the voice to speak');
      if (wait === 'agent') await page.until(`!document.querySelector('.ts-call-work').hidden`, seconds, 'the agent to work');
      if (wait === 'quiet') await page.until(quiet(settle), seconds, 'the voice to be quiet');
      if (wait === 'done') await page.until(quiet(1.5, true), seconds, 'the agent to be done, and its answer told');
      if (picture) await shot(picture);
      if (hangup) await page.click('.ts-call-leave');
    }
  } catch (e) { problems.push(e.message); }
  await shot('end');
  const events = await log(), lost = await page.run(() => window.__call.lost()), messages = await page.run(`(${parts.history} || []).map(({ role, content, call }) => ({ role, content, call }))`);
  if (sound) writeFileSync(path.join(output, id + '.wav'), recording(await page.run(() => window.__call.sound)));
  if (lost) problems.push(`${lost} of the tasks that the voice gave the agent did not reach it`);
  const spoken = events.filter(e => e[1] === '< all audio').map(e => e[2]), still = spoken.map(s => s.still), longest = Math.max(0, ...spoken.map(s => s.longest));
  for (const answer of spoken) if (answer.longest > +silence) problems.push(`the voice said nothing for ${answer.longest.toFixed(1)} s in the middle of an answer`);
  for (const answer of spoken) if (answer.seconds > 2 * answer.usual + 3) problems.push(`the voice took ${answer.seconds} s for words that take ${answer.usual} s`);
  await page.close();
  // How long after the user's last word the voice was heard, and what it said before their next.
  const answers = events.filter(e => e[1] === 'user ends').map(([at, , clip]) => {
    const [next] = events.find(e => e[0] > at && e[1] === 'user speaks') ?? [Infinity], after = events.filter(e => e[0] > at && e[0] < next);
    const first = after.find(e => e[1] === 'state' && e[2] === 'speaking');
    return { clip, seconds: first ? +(first[0] - at).toFixed(2) : null, words: after.filter(e => e[1] === '< response.output_audio_transcript.done').map(e => e[2]).join('\n') };
  });
  steps.filter(step => step.say).forEach(({ say, answer }, i) => {
    const words = answers[i]?.words ?? '';
    if (answer && !new RegExp(answer, 'su').test(words)) problems.push(`the answer to ${say} does not match ${answer}: ${words.slice(0, 200)}`);
  });
  const noise = page.log.filter(line => !/^(log|info|debug):/.test(line));
  writeFileSync(path.join(output, id + '.json'), JSON.stringify({ events, messages, noise, problems }, null, 1));
  console.log(`${problems.length ? 'FAIL' : 'ok'} ${id}: ${answers.map(a => `${a.clip.replace('.wav', '')} ${a.seconds ?? '-'} s`).join(', ')}; stood still ${still.filter(s => s > 0.05).length} of ${still.length} times, ${still.reduce((a, b) => a + b, 0).toFixed(1)} s of ${spoken.reduce((a, s) => a + s.seconds, 0).toFixed(0)}, at most ${longest.toFixed(1)} s at once${problems.length ? '\n  ' + problems.join('\n  ') : ''}${noise.length ? '\n  page: ' + noise.slice(0, 5).join('\n  page: ') : ''}`);
  return { id, answers, still, longest, problems, noise, messages };
}
