#!/usr/bin/env node
// The page's side of a call (TensorSharp.Chat/WebUi/voice.js) against stand-ins for the live conversation, the host, the chat, the microphone and
// the loudspeaker. No model, sound device or browser is needed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../../TensorSharp.Chat/WebUi/voice.js', import.meta.url), 'utf8');

const TEXTS = {
  addition: '{request} (in their words: {words})', started: 'STARTED', added: 'ADDED', working: 'WORKING {now} AFTER {done}',
  idle: 'IDLE', stopped: 'STOPPED', finished: 'FINISHED {answer}', cut: 'CUT {done} THEN {answer}', failed: 'FAILED {answer}',
};

class Element {
  constructor() { this.children = []; this.dataset = {}; this.attributes = {}; this.listeners = {}; this.textContent = ''; this.style = { setProperty() {} }; }
  append(...nodes) { for (const node of nodes) { node.parent = this; this.children.push(node); } }
  remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); }
  setAttribute(name, value) { this.attributes[name] = value; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  addEventListener(name, action) { this.listeners[name] = action; }
  find(name) { return this.className?.split(' ').includes(name) ? this : this.children.map(child => child.find(name)).find(Boolean); }
}

/** Time that passes when a test says so. */
class Clock {
  now = 1000;
  timers = new Map();
  last = 0;
  set = (action, ms, every) => { this.timers.set(++this.last, { action, at: this.now + ms, every }); return this.last; };
  clear = id => { this.timers.delete(id); };
  async pass(seconds) {
    const end = this.now + 1000 * seconds;
    for (;;) {
      await settle();
      const [id, next] = [...this.timers].filter(([, timer]) => timer.at <= end).sort((a, b) => a[1].at - b[1].at)[0] || [];
      if (!next) break;
      this.now = next.at;
      if (next.every) next.at += next.every; else this.timers.delete(id);
      next.action();
    }
    this.now = end;
    await settle();
  }
}

async function settle() { for (let i = 0; i < 5; i++) await new Promise(setImmediate); }

/**
 * A page with a chat and its call. `app`: the microphone and the loudspeaker are the app's own; `listens(time)`: what getUserMedia does the nth time (an
 * error's name, or nothing); `connects(time)`: whether the live conversation is to be had then; `add(body, time)`: what the host answers to /api/chat/add.
 */
function phone({ app = false, listens = () => null, connects = () => true, sees = true, agent = TEXTS, add = async () => ({ read: true }) } = {}) {
  const clock = new Clock(), mount = new Element(), sockets = [], tracks = [], added = [], history = [], listeners = {};
  const it = {
    clock, sockets, tracks, added, history, asked: [], told: [], unheard: [], notes: [], worklets: [], unwritten: new Set(), turn: null, ended: undefined, stops: 0, app: { sockets: [], accepts: () => true },
    /** The live conversation's last connection, and what the page has said on it but sound. */
    get live() { return sockets.at(-1); },
    get said() { return it.live.sent.filter(message => message.type !== 'input_audio_buffer.append'); },
    count: type => it.said.filter(message => message.type === type).length,
    get items() { return it.said.filter(message => message.type === 'conversation.item.create').map(message => message.item); },
    get words() { return it.items.filter(item => item.type === 'message').map(item => `${item.role}: ${item.content.map(part => part.text ?? part.image_url).join('|')}`); },
    get outputs() { return it.items.filter(item => item.type === 'function_call_output').map(item => item.output); },
    hears(type, more = {}) { it.live.onmessage({ data: JSON.stringify({ type, ...more }) }); },
    get bar() { return mount.children[0]; },
    get state() { return it.bar.find('ts-call-state').textContent; },
    get work() { return it.bar.find('ts-call-work').textContent; },
    /** The agent begins a turn, and ends it. */
    begins(message) {
      if (!history.includes(message)) history.push(message);
      const turn = it.turn = { asked: message, request: message.content, since: clock.now, session: 'chat-1', progress: context.window.TensorSharpVoice.progress() };
      turn.finished = new Promise(resolve => { turn.end = async outcome => { if (it.turn === turn) it.turn = null; resolve(outcome); await settle(); }; });
      return turn;
    },
    type(content, { pictures = [], files = false } = {}) {
      const message = { role: 'user', content, call: 'said' };
      history.push(message); it.call.say(content, message, pictures, files);
      return message;
    },
    /** The voice calls a function in a reply of its own. */
    async calls(name, given = {}, id = 'reply-' + Math.random()) {
      it.hears('response.created', { response: { id } });
      it.hears('response.function_call_arguments.done', { response_id: id, call_id: 'call-' + id, name, arguments: JSON.stringify(given) });
      it.hears('response.done', { response: { id, status: 'completed' } });
      await settle();
    },
    async starts() { it.call = context.window.TensorSharpVoice.call(page); await clock.pass(0.3); return it; },
  };
  class Socket {
    constructor(url) {
      this.url = String(url); this.sent = []; this.sounds = []; this.readyState = 0;
      const mine = this.url.includes('/v1/realtime') ? sockets : it.app.sockets, time = mine.push(this) - 1;
      setImmediate(() => {
        if (!(mine === sockets ? connects(time) : it.app.accepts(time))) { this.close(); return; }
        this.readyState = 1;
        this.onmessage({ data: JSON.stringify(mine === sockets ? { type: 'session.created' } : { listens: true }) });
      });
    }
    send(data) { assert.equal(this.readyState, 1); if (typeof data === 'string') this.sent.push(JSON.parse(data)); else this.sounds.push(data); }
    close() { if (this.readyState === 3) return; this.readyState = 3; setImmediate(() => this.onclose()); }
  }
  class AudioContext {
    sampleRate = 48000; state = 'running'; destination = {}; audioWorklet = { addModule: async address => { it.worklets.push(address); } };
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    async close() { this.state = 'closed'; }
  }
  class AudioWorkletNode {
    constructor() {
      const port = this.port = { postMessage(message) { if (message.clear) setImmediate(() => port.onmessage({ data: { cleared: message.clear, items: [] } })); } };
    }
    connect() {}
    disconnect() {}
  }
  const document = { visibilityState: 'visible', createElement: () => new Element(), addEventListener: (name, action) => { listeners[name] = action; }, removeEventListener() {} };
  const context = vm.createContext({
    document, console: { warn() {} }, performance: { now: () => clock.now }, setTimeout: (action, ms) => clock.set(action, ms), clearTimeout: clock.clear,
    setInterval: (action, ms) => clock.set(action, ms, ms), clearInterval: clock.clear, location: { href: 'http://localhost:5000/' }, btoa, atob, Blob, WebSocket: Socket,
    AudioWorkletNode, Date: class extends Date { static now() { return clock.now; } }, URL,
    FileReader: class { readAsDataURL(blob) { blob.text().then(text => { this.result = 'data:' + text; this.onload(); }); } },
    navigator: { language: 'en', mediaDevices: { async getUserMedia() {
      const wrong = listens(tracks.length);
      const track = { enabled: true, stopped: false, stop() { track.stopped = true; } };
      tracks.push(track);
      if (wrong) throw Object.assign(new Error('nothing to hear with'), { name: wrong });
      return { getTracks: () => [track], getAudioTracks: () => [track] };
    } } },
    async fetch(url, options) {
      if (url === '/api/voice/call') {
        // (The host makes an account of the chat for the voice.)
        const said = JSON.parse(options.body).messages.map(({ role, content, call }) => `${call || role}: ${content}`).join('; ');
        const items = said ? [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: `SO FAR ${said}` }] }] : [];
        return new Response(JSON.stringify({ url: '/v1/realtime', session: { audio: { input: { transcription: {} } } }, items, agent, sees }));
      }
      if (url === '/api/chat/add') { const body = JSON.parse(options.body); added.push(body); return new Response(JSON.stringify(await add(body, added.length - 1))); }
      if (url.startsWith('/missing')) return new Response('', { status: 404, statusText: 'Not Found' });
      return new Response(url);
    },
  });
  context.window = context;
  context.AudioContext = AudioContext;
  const page = {
    mount, sound: app ? '/sound' : undefined, choices: () => ({}), history: () => history,
    caption(role) {
      const message = { role, content: '', call: 'said' };
      history.push(message); it.unwritten.add(message);
      return { set(text, whole) { message.content = text; it.unwritten[whole ? 'delete' : 'add'](message); if (whole && !text) history.splice(history.indexOf(message), 1); } };
    },
    working: () => it.turn, doing: () => '',
    show(request, message) {
      if (message) message.call = 'task'; else history.push(message = { role: 'user', content: request, call: 'task' });
      return message;
    },
    ask(message) { it.asked.push(message.content); it.begins(message); },
    told(turn, message) { it.told.push([turn.asked.content, message.content]); },
    stop() { it.stops++; it.turn.end({ stopped: true }); },
    unheard(messages) { it.unheard.push(Array.from(messages, message => message.content)); },
    note(text) { it.notes.push(text); },
    changed(on, error) { if (!on) it.ended = error; },
  };
  vm.runInContext(source, context);
  return it;
}

test('a call plays and listens with code from data: addresses: with a blob: one WebKit has the whole page stand still now and then', async () => {
  const ui = await phone().starts(), data = 'data:text/javascript,';
  assert.ok(ui.worklets.every(address => address.startsWith(data)));
  const codes = ui.worklets.map(address => decodeURIComponent(address.slice(data.length)));
  codes.forEach(code => new vm.Script(code));
  assert.deepEqual(codes.map(code => /registerProcessor\('([^']+)'/.exec(code)[1]), ['ts-play', 'ts-capture']);
});

test('a voice that runs dry falls silent softly and waits for a little more: else it is played as it came', async () => {
  const ui = await phone().starts(), rate = 24000;
  let Player = null;
  vm.runInNewContext(decodeURIComponent(ui.worklets[0].slice('data:text/javascript,'.length)), {
    sampleRate: rate, AudioWorkletProcessor: class { constructor() { this.port = { postMessage() {} }; } }, registerProcessor: (_, made) => { Player = made; },
  });
  const player = new Player(), heard = [];
  const plays = seconds => { for (let i = 0; i < seconds * rate / 128; i++) { const sound = new Float32Array(128); player.process([], [[sound]]); heard.push(...sound); } };
  const comes = (seconds, level = 0.5) => player.port.onmessage({ data: { id: 'answer', samples: new Float32Array(seconds * rate).fill(level) } });
  const jumps = () => Math.max(...heard.map((v, i) => Math.abs(v - (heard[i - 1] || 0))));
  comes(0.08);
  plays(0.05);
  assert.ok(heard.every(v => v === 0), 'one piece is not enough');
  comes(0.08);
  plays(0.1);
  comes(0.08);
  plays(0.3);
  const first = heard.filter(v => v !== 0);
  assert.equal(first.length, 0.24 * rate, 'nothing is left out');
  assert.equal(first.filter(v => v !== 0.5).length, 2 * (0.005 * rate - 1), 'only its beginning and its end are softer');
  assert.ok(jumps() < 0.01);
  // It goes on once there is enough again, and what follows the end of one answer does so without a gap.
  comes(0.08);
  plays(0.1);
  assert.equal(heard.filter(v => v !== 0).length, first.length);
  comes(0.08);
  player.port.onmessage({ data: { id: 'answer' } });
  player.port.onmessage({ data: { id: 'next', samples: new Float32Array(0.2 * rate).fill(0.5) } });
  plays(0.16);
  assert.ok(jumps() < 0.01);
  assert.equal(heard.at(-1), 0.5);
});

test('a turn that runs when the call begins is its agent: the voice knows of it, adds to it and tells what came of it', async () => {
  const ui = phone();
  ui.history.push({ role: 'user', content: 'Hello' }, { role: 'assistant', content: 'Hello!' });
  const turn = ui.begins({ role: 'user', content: 'Compare the flights to Rome' });
  await ui.clock.pass(30);
  await ui.starts();
  assert.deepEqual(ui.words, ['user: SO FAR user: Hello; assistant: Hello!; user: Compare the flights to Rome']);
  const [asked, begun] = ui.items.slice(-2);
  assert.deepEqual([asked.name, JSON.parse(asked.arguments), begun.output], ['ask_agent', { request: 'Compare the flights to Rome' }, 'STARTED']);
  assert.equal(asked.call_id, begun.call_id);
  assert.equal(ui.count('response.create'), 0, 'nobody has asked anything yet');
  assert.equal(ui.work, 'Agent: Compare the flights to Rome');

  await ui.calls('check_agent');
  assert.equal(ui.outputs.at(-1), 'WORKING thinking about the next step, and nothing is running AFTER nothing yet');
  await ui.calls('ask_agent', { request: 'Trains as well' });
  assert.equal(ui.outputs.at(-1), 'ADDED');
  assert.equal(ui.added.length, 1);
  assert.equal(ui.added[0].sessionId, 'chat-1');
  assert.deepEqual(ui.added[0].message, { role: 'user', content: 'Trains as well', call: 'task' }, 'as the chat has it, for a host that keeps the chat');
  assert.deepEqual(ui.told, [['Compare the flights to Rome', 'Trains as well']]);
  assert.deepEqual(ui.asked, [], 'the turn goes on: nothing takes its place');

  await turn.end({ answer: 'The train (€45) is the cheapest, see [the list](/files/1). 苹果（3个）和梨\n```js\nf(x)\n```' });
  await ui.clock.pass(1);
  assert.equal(ui.outputs.at(-1), 'FINISHED The train, €45, is the cheapest, see the list. 苹果，3个，和梨\n(code)', 'the voice would not say what stands in brackets');
  assert.equal(ui.said.at(-1).type, 'response.create');
  await ui.calls('check_agent');
  assert.equal(ui.outputs.at(-1), 'IDLE');
});

test('the voice is told what the agent has done and is doing, and not what it thinks or only writes: it takes that for done', async () => {
  const ui = phone(), turn = ui.begins({ role: 'user', content: 'Count to 300 in a script' });
  await ui.starts();
  const told = async (...frames) => { frames.forEach(turn.progress.take); await ui.calls('check_agent'); return ui.outputs.at(-1).slice('WORKING '.length); };
  const ended = (tool, step = {}) => [{ skill_step: tool, agent_id: '/root', ok: true, ...step }, { tool_progress: 'finished', tool }];
  const thinks = 'thinking about the next step, and nothing is running', writes = 'preparing the next step, which has not begun: ';
  assert.equal(await told({ thinking: 'I write count.py. The script is written. Now I run it.' }), `${thinks} AFTER nothing yet`);
  assert.equal(await told({ tool_progress: 'writing', tool: 'write_file', text: '{"path":"count.py"' }), `${writes}write file AFTER nothing yet`);
  assert.equal(await told({ tool_progress: 'running', tool: 'write_file', detail: 'count.py', seconds: 0 }, ...ended('write_file')), `${thinks} AFTER write file: count.py`);
  const counts = { tool_progress: 'running', tool: 'shell', detail: 'python count.py', seconds: 0 };
  assert.equal(await told(counts, { ...counts, detail: null, seconds: 17.8 }), 'running this, for 18 seconds so far, and waiting for it to end: shell: python count.py AFTER write file: count.py');
  assert.match(await told({ ...counts, detail: null, seconds: 290 }), /^running this, for 5 minutes so far/);
  assert.equal(await told({ skill_step: 'read_file', agent_id: '/root/helper', ok: true }, ...ended('shell', { ok: false })), `${thinks} AFTER write file: count.py; shell: python count.py (failed)`);
  const clicks = { tool_progress: 'running', tool: 'mcp__computer__click', detail: null };
  assert.match(await told(clicks, ...ended('mcp__computer__click'), clicks, ...ended('mcp__computer__click')), /\(failed\); computer click \(2 times\)$/, 'the last command is not theirs');
  assert.match(await told({ token: "I'll count them now." }), /^thinking/, 'it may be a note before the next step');
  assert.match(await told(...Array(40).fill({ token: ' more' })), /^writing my answer/);
  for (let i = 0; i < 30; i++) ended('read_file', { detail: `${i}.txt` }).forEach(turn.progress.take);
  const steps = (await told()).split(' AFTER ')[1].split('; ');
  assert.deepEqual([steps.length, steps[0], steps[1], steps.at(-1)], [11, '…', 'read file: 20.txt', 'read file: 29.txt']);
  assert.ok((await told({ tool_progress: 'running', tool: 'skills_run', detail: 'x'.repeat(5000) })).length < 600);
});

test('a reply of the agent that reached its limit is not told as finished: the voice hears what is done, and that it was cut', async () => {
  const made = [{ tool_progress: 'running', tool: 'shell', detail: 'mkdir site', seconds: 0 }, { skill_step: 'shell', agent_id: '/root', ok: true }, { tool_progress: 'finished', tool: 'shell' }];
  for (const [steps, outcome, told] of [
    [made, { answer: 'Now the page:', cut: true }, 'CUT shell: mkdir site THEN Now the page:'],
    [[], { answer: '', cut: true }, 'CUT nothing yet THEN (nothing)'],
    [made, { answer: '' }, 'FINISHED (nothing)'],
  ]) {
    const ui = phone(), turn = ui.begins({ role: 'user', content: 'Make a page and open it' });
    await ui.starts();
    steps.forEach(turn.progress.take);
    await turn.end(outcome);
    await ui.clock.pass(1);
    assert.equal(ui.outputs.at(-1), told);
  }
});

test('what an earlier call has asked for is told to the voice as such, and it can stop it', async () => {
  const ui = phone();
  ui.begins({ role: 'user', content: 'Book the train', call: 'task' });
  await ui.starts();
  assert.deepEqual(ui.items.slice(-2).map(item => item.name ?? item.output), ['ask_agent', 'STARTED']);
  await ui.calls('stop_agent');
  assert.equal(ui.stops, 1);
  assert.equal(ui.outputs.at(-1), 'STOPPED');
  await ui.clock.pass(2);
  assert.equal(ui.outputs.at(-1), 'STOPPED', 'nothing is told of a turn that was stopped');
});

test('a turn that the keyboard begins during the call is followed too, and told again after a reconnection', async () => {
  const ui = phone();
  await ui.starts();
  assert.deepEqual(ui.items, []);
  const turn = ui.begins({ role: 'user', content: 'Read the attached report' });
  await ui.clock.pass(0.3);
  assert.deepEqual(ui.items.map(item => item.name ?? item.output), ['ask_agent', 'STARTED']);
  ui.live.close();
  await ui.clock.pass(1);
  assert.equal(ui.sockets.length, 2);
  assert.deepEqual(ui.items.map(item => item.name ?? item.output ?? item.role), ['user', 'ask_agent', 'STARTED']);
  await turn.end({ error: 'The disk is full.' });
  await ui.clock.pass(1);
  assert.equal(ui.outputs.at(-1), 'FAILED The disk is full.');
});

test('the voice is not told what it has asked for itself', async () => {
  const ui = phone();
  await ui.starts();
  await ui.calls('ask_agent', { request: 'Find a hotel' });
  await ui.clock.pass(1);
  assert.deepEqual(ui.asked, ['Find a hotel']);
  assert.deepEqual(ui.items.map(item => item.name ?? item.output), ['STARTED']);
});

test('what waits for the agent when the user hangs up is given to it, and nothing is told', async () => {
  const ui = phone({ add: async () => ({ read: false }) });
  const turn = ui.begins({ role: 'user', content: 'First' });
  await ui.starts();
  await ui.calls('ask_agent', { request: 'Second' });
  ui.type('Third, with a file', { files: true });
  await settle();
  assert.deepEqual(ui.history.map(message => message.content), ['First', 'Second', 'Third, with a file'], 'they are in the chat at once');
  const live = ui.live, said = live.sent.length;
  ui.call.hangUp();
  assert.equal(ui.ended, null);
  assert.deepEqual(ui.asked, []);
  await turn.end({ answer: 'Done' });
  assert.deepEqual(ui.asked, ['Second']);
  await ui.turn.end({ answer: 'Done' });
  assert.deepEqual(ui.asked, ['Second', 'Third, with a file']);
  assert.equal(live.sent.length, said);
  assert.deepEqual(ui.unheard, []);
});

test('what the voice has just asked for is not lost when the user hangs up while their words are still being written down', async () => {
  const ui = phone();
  await ui.starts();
  ui.hears('conversation.item.added', { item: { id: 'words', role: 'user', content: [{ type: 'input_audio' }] } });
  await ui.calls('ask_agent', { request: 'Find a hotel' });
  assert.deepEqual(ui.asked, []);
  ui.call.hangUp();
  await ui.clock.pass(2);
  assert.deepEqual(ui.asked, ['Find a hotel']);
  assert.deepEqual(ui.history.map(message => message.content), ['(spoken)', 'Find a hotel']);
});

test('the words of the user are in the chat while they speak, and put right when all of them are written down', async () => {
  const ui = phone();
  await ui.starts();
  const words = () => ui.history.map(message => [message.role, message.content]);
  ui.hears('input_audio_buffer.speech_started', { item_id: 'a' });
  assert.deepEqual(words(), []);
  ui.hears('conversation.item.input_audio_transcription.delta', { item_id: 'a', delta: 'Read an' });
  ui.hears('conversation.item.input_audio_transcription.delta', { item_id: 'a', delta: ' email' });
  assert.deepEqual(words(), [['user', 'Read an email']]);
  // The turn ends: its item is that one, and the reply comes after it.
  ui.hears('conversation.item.added', { item: { id: 'a', role: 'user', content: [{ type: 'input_audio' }] } });
  ui.hears('response.output_item.added', { item: { id: 'b', type: 'message' } });
  ui.hears('response.output_audio_transcript.delta', { item_id: 'b', delta: 'To whom?' });
  assert.deepEqual(words(), [['user', 'Read an email'], ['assistant', 'To whom?']]);
  ui.hears('conversation.item.input_audio_transcription.completed', { item_id: 'a', transcript: 'Write an email.' });
  assert.deepEqual(words(), [['user', 'Write an email.'], ['assistant', 'To whom?']]);
});

test('words that were being written down when the connection was lost are not waited for', async () => {
  const ui = phone();
  await ui.starts();
  for (const id of ['a', 'b']) ui.hears('conversation.item.added', { item: { id, role: 'user', content: [{ type: 'input_audio' }] } });
  ui.hears('conversation.item.input_audio_transcription.delta', { item_id: 'a', delta: 'Find a' });
  ui.hears('response.output_item.added', { item: { id: 'c', type: 'message' } });
  ui.hears('response.output_audio_transcript.delta', { item_id: 'c', delta: 'Let me' });
  ui.hears('conversation.item.added', { item: { id: 'd', role: 'user', content: [{ type: 'input_audio' }] } });
  assert.equal(ui.unwritten.size, 3);
  ui.live.close();
  await ui.clock.pass(1);
  assert.equal(ui.sockets.length, 2);
  assert.equal(ui.unwritten.size, 0, 'the chat would show nothing that comes after them');
  assert.deepEqual(ui.history.map(message => message.content), ['Find a (spoken)', 'Let me', '(spoken)']);
});

test('who stops the agent means what waits for it as well', async () => {
  const ui = phone({ add: async () => ({ read: false }) });
  const turn = ui.begins({ role: 'user', content: 'First' });
  await ui.starts();
  await ui.calls('ask_agent', { request: 'Second' });
  await turn.end({ stopped: true });
  await ui.clock.pass(2);
  assert.deepEqual(ui.asked, []);
});

test('what was typed for a call that never opens goes to the agent', async () => {
  const ui = phone({ connects: () => false });
  await ui.starts();
  ui.type('One');
  ui.type('Two', { pictures: ['/missing.png'] });
  await ui.clock.pass(20);
  assert.equal(ui.sockets.length, 6);
  assert.equal(ui.ended, 'The connection was lost.');
  assert.deepEqual(ui.unheard, [['One', 'Two']]);
  assert.deepEqual(ui.notes, []);
});

test('what was typed and not answered yet goes to the agent when the user hangs up', async () => {
  const ui = phone();
  await ui.starts();
  ui.type('Answered');
  await settle();
  ui.hears('response.created', { response: { id: 'a' } });
  ui.hears('response.output_item.added', { item: { id: 'item-a', type: 'message' } });
  ui.hears('response.done', { response: { id: 'a', status: 'completed' } });
  ui.type('Unanswered');
  await settle();
  ui.call.hangUp();
  assert.deepEqual(ui.unheard, [['Unanswered']]);
});

test('messages typed while connecting reach the voice once each, in their order, and have one answer', async () => {
  const ui = phone();
  ui.history.push({ role: 'user', content: 'Before' });
  const starting = ui.starts();
  ui.type('Look at this', { pictures: ['/picture'] });
  ui.type('And tell me the time');
  await starting;
  assert.deepEqual(ui.words, ['user: SO FAR user: Before', 'user: data:/picture|Look at this', 'user: And tell me the time']);
  assert.equal(ui.count('response.create'), 1);

  // ... and so it is on a new connection, for what has no answer by then.
  ui.hears('response.created', { response: { id: 'a' } });
  ui.live.close();
  await ui.clock.pass(0.05);
  ui.type('Are you there?');
  await ui.clock.pass(1);
  assert.equal(ui.sockets.length, 2);
  assert.deepEqual(ui.words, ['user: SO FAR user: Before', 'user: data:/picture|Look at this', 'user: And tell me the time', 'user: Are you there?']);
  assert.equal(ui.count('response.create'), 1);
});

test('an answer that is refused because another has just begun is asked for again after that', async () => {
  const ui = phone();
  await ui.starts();
  ui.type('What time is it?');
  await settle();
  ui.hears('response.created', { response: { id: 'to-what-was-said' } });
  ui.hears('error', { error: { code: 'conversation_already_has_active_response', message: 'busy' } });
  assert.equal(ui.count('response.create'), 1);
  ui.hears('response.done', { response: { id: 'to-what-was-said', status: 'completed' } });
  assert.equal(ui.count('response.create'), 2);
});

test('a picture that cannot be shown is said, and its words are read without it', async () => {
  const ui = phone();
  await ui.starts();
  ui.type('What is this?', { pictures: ['/missing.png'] });
  await settle();
  assert.deepEqual(ui.words, ['user: What is this?']);
  assert.deepEqual(ui.notes, ['The picture could not be shown on the call: Not Found']);
});

test('what the voice cannot take goes to the agent, or is an ordinary message where the model has none', async () => {
  const blind = phone({ sees: false });
  await blind.starts();
  blind.type('What is this?', { pictures: ['/missing.png'] });
  await settle();
  assert.deepEqual([blind.asked, blind.words, blind.notes], [['What is this?'], [], []]);
  const alone = phone({ agent: null });
  const starting = alone.starts();
  alone.type('Read this', { files: true });
  alone.type('and this', { files: true });
  await starting;
  assert.deepEqual([alone.asked, alone.unheard], [[], [['Read this', 'and this']]]);
});

test('a reply that failed is shown in the bar, and three in a row end the call with why', async () => {
  const ui = phone();
  await ui.starts();
  const fails = id => {
    ui.hears('response.created', { response: { id } });
    ui.hears('response.done', { response: { id, status: 'failed', status_details: { type: 'failed', error: { message: 'The graphics processor is busy.' } } } });
  };
  assert.equal(ui.state, 'Speak whenever you like');
  fails('a');
  fails('b');
  assert.equal(ui.state, 'The voice could not answer. Please say it again.');
  ui.hears('input_audio_buffer.speech_started');
  assert.equal(ui.state, 'Listening…');
  ui.hears('input_audio_buffer.speech_stopped');
  ui.hears('response.created', { response: { id: 'c' } });
  ui.hears('response.done', { response: { id: 'c', status: 'cancelled' } });
  assert.equal(ui.state, 'The voice could not answer. Please say it again.', 'a reply that was interrupted proves nothing');
  ui.hears('response.created', { response: { id: 'd' } });
  ui.hears('response.done', { response: { id: 'd', status: 'completed' } });
  assert.equal(ui.state, 'Speak whenever you like');
  fails('e');
  fails('f');
  assert.equal(ui.ended, undefined);
  fails('g');
  assert.equal(ui.ended, 'The graphics processor is busy.');
  assert.ok(ui.tracks.every(track => track.stopped));
});

test('the host is asked again about the same addition: after a while, and when the connection was lost', async () => {
  const ui = phone({ add: async (body, time) => {
    if (time === 1) throw new TypeError('Load failed');
    return { read: [null, null, null, true][time] };
  } });
  ui.begins({ role: 'user', content: 'Compare the flights' });
  await ui.starts();
  await ui.calls('ask_agent', { request: 'Trains as well' });
  await ui.clock.pass(3);
  assert.equal(ui.added.length, 4);
  assert.ok(ui.added[0].id);
  assert.equal(new Set(ui.added.map(body => JSON.stringify(body))).size, 1);
  assert.equal(ui.told.length, 1);
  assert.deepEqual(ui.asked, []);
});

test('an addition is asked about as long as the turn goes on, and is not done twice where nobody can say what became of it', async () => {
  let reachable = false;
  const lost = async () => { if (!reachable) throw new TypeError('Load failed'); return { read: true }; };
  const ui = phone({ add: lost });
  ui.begins({ role: 'user', content: 'Compare the flights' });
  await ui.starts();
  await ui.calls('ask_agent', { request: 'Trains as well' });
  await ui.clock.pass(60);
  reachable = true;
  await ui.clock.pass(5);
  assert.equal(ui.told.length, 1);

  const gone = phone({ add: async () => { throw new TypeError('Load failed'); } });
  const turn = gone.begins({ role: 'user', content: 'Compare the flights' });
  await gone.starts();
  await gone.calls('ask_agent', { request: 'Trains as well' });
  await turn.end({ error: 'The connection was lost.' });
  await gone.clock.pass(60);
  const tries = gone.added.length;
  await gone.clock.pass(60);
  assert.equal(gone.added.length, tries);
  assert.deepEqual([gone.told, gone.asked], [[], []]);
  assert.equal(gone.history.at(-1).content, 'Trains as well', 'it stays in the chat');
});

test('the browser\'s microphone is opened again when it is gone, as often as the conversation', async () => {
  const wrong = [null, 'NotReadableError', 'NotFoundError', null];
  const ui = phone({ listens: time => wrong[time] });
  await ui.starts();
  assert.equal(ui.tracks.length, 1);
  await ui.clock.pass(10);
  ui.tracks[0].onended();
  await ui.clock.pass(0.2);
  assert.equal(ui.state, 'The connection was lost. Trying again…');
  await ui.clock.pass(3);
  assert.equal(ui.tracks.length, 4);
  assert.equal(ui.ended, undefined);
  assert.equal(ui.state, 'Speak whenever you like');
});

test('a microphone that does not come back ends the call, and one that is refused does so at once', async () => {
  const silent = phone({ listens: time => time ? 'NotReadableError' : null });
  await silent.starts();
  silent.tracks[0].onended();
  await silent.clock.pass(20);
  assert.equal(silent.tracks.length, 6);
  assert.equal(silent.ended, 'The microphone could not be used: nothing to hear with');

  const refused = phone({ listens: time => time ? 'NotAllowedError' : null });
  await refused.starts();
  refused.tracks[0].onended();
  await refused.clock.pass(0.2);
  assert.equal(refused.ended, 'The microphone is not allowed. Allow it for this page and try again.');

  const never = phone({ listens: () => 'NotReadableError' });
  await never.starts();
  assert.equal(never.tracks.length, 1, 'who has just begun a call is told at once');
  assert.equal(never.ended, 'The microphone could not be used: nothing to hear with');
});

test('the app\'s loudspeaker gets a little more before it begins and after it has run dry: else it would break off after each piece that comes late', async () => {
  const ui = await phone({ app: true }).starts(), [line] = ui.app.sockets;
  // (80 ms. The app says what was heard, here 0.2 s later.)
  const comes = (pieces = 1) => { for (let i = 0; i < pieces; i++) ui.hears('response.output_audio.delta', { item_id: 'answer', delta: btoa('\x10\x10'.repeat(1920)) }); };
  const given = () => line.sounds.reduce((sum, sound) => sum + sound.byteLength / 2, 0) / 1920;
  ui.hears('response.created', { response: { id: 'reply' } });
  ui.hears('response.output_item.added', { response_id: 'reply', item: { id: 'answer', type: 'message', role: 'assistant' } });
  comes();
  assert.equal(given(), 0);
  comes();
  assert.equal(given(), 2);
  await ui.clock.pass(0.1);
  comes();
  assert.equal(given(), 3, 'in time: at once');
  await ui.clock.pass(0.16);
  comes();
  assert.equal(given(), 3, 'late: one piece would be over before the next');
  await ui.clock.pass(0.085);
  comes();
  assert.equal(given(), 5);
  await ui.clock.pass(0.085);
  comes();
  assert.equal(given(), 6);
  // What is left of an answer goes out with its end.
  await ui.clock.pass(1);
  comes();
  assert.equal(given(), 6);
  ui.hears('response.output_audio.done', { item_id: 'answer' });
  assert.equal(given(), 7);
});

test('the app\'s microphone comes back after the device has slept, unless the app says why not', async () => {
  const ui = phone({ app: true });
  await ui.starts();
  await ui.clock.pass(10);
  ui.app.accepts = time => time > 3;
  ui.app.sockets[0].close();
  await ui.clock.pass(5);
  assert.equal(ui.app.sockets.length, 5);
  assert.equal(ui.ended, undefined);
  assert.equal(ui.state, 'Speak whenever you like');
  const sound = ui.app.sockets.at(-1);
  sound.onmessage({ data: JSON.stringify({ error: 'Another app uses the microphone.' }) });
  sound.close();
  await settle();
  assert.equal(ui.ended, 'Another app uses the microphone.');
});
