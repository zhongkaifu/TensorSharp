#!/usr/bin/env node
// Exercise the shipped WebUX handlers against a controlled HTTP/SSE boundary.
// No model, native inference library, or browser installation is required.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('../../TensorSharp.Server.Host/wwwroot/index.html', import.meta.url), 'utf8');
const voice = { window: {}, location: { href: 'http://localhost/' } };
vm.runInNewContext(readFileSync(new URL('../../TensorSharp.Chat/WebUi/voice.js', import.meta.url), 'utf8'), voice);

function section(start, end) {
  const first = html.indexOf(start);
  const last = html.indexOf(end, first);
  assert.ok(first >= 0 && last > first, `Missing shipped handler: ${start}`);
  return html.slice(first, last);
}

class Element {
  constructor(className = '') {
    this.className = className;
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.textContent = '';
    this.attributes = {};
    this.listeners = {};
  }
  appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
  insertBefore(child, before) {
    if (child.parentNode === this) this.children.splice(this.children.indexOf(child), 1);
    child.parentNode = this;
    this.children.splice(before ? this.children.indexOf(before) : this.children.length, 0, child);
  }
  get nextSibling() { return this.parentNode.children[this.parentNode.children.indexOf(this) + 1] || null; }
  get classList() {
    const names = () => this.className.split(' ').filter(Boolean);
    return {
      add: name => { if (!names().includes(name)) this.className = [...names(), name].join(' '); },
      remove: (...gone) => { this.className = names().filter(name => !gone.includes(name)).join(' '); },
    };
  }
  remove() { this.removed = true; if (this.parentNode) this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1); }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener(name, action) { this.listeners[name] = action; }
  querySelector(selector) {
    const name = selector.slice(1);
    for (const child of this.children) {
      if (child.className.split(' ').includes(name)) return child;
      const nested = child.querySelector(selector);
      if (nested) return nested;
    }
    return null;
  }
  querySelectorAll(selector) {
    const name = selector.split(/[ :]/)[0].slice(1);
    return this.children.flatMap(child => [...(child.className.split(' ').includes(name) ? [child] : []), ...child.querySelectorAll(selector)]);
  }
  set innerHTML(value) {
    this._html = value;
    this.children = [];
    if (this.className === 'thinking-block') this.appendChild(new Element('thinking-content'));
  }
  get innerHTML() { return this._html || ''; }
}

class Stream {
  constructor(signal, deferAbort) {
    this.signal = signal;
    this.deferAbort = deferAbort;
    this.chunks = [];
    signal.addEventListener('abort', () => {
      if (!deferAbort && this.waiter) {
        this.waiter.reject(new DOMException('Canceled', 'AbortError'));
        this.waiter = null;
      }
    });
  }
  read() {
    if (this.signal.aborted && !this.deferAbort) return Promise.reject(new DOMException('Canceled', 'AbortError'));
    if (this.chunks.length) return Promise.resolve(this.chunks.shift());
    return new Promise((resolve, reject) => { this.waiter = { resolve, reject }; });
  }
  deliver(chunk) {
    if (this.waiter) {
      this.waiter.resolve(chunk);
      this.waiter = null;
    } else this.chunks.push(chunk);
  }
  frame(data) { this.deliver({ done: false, value: new TextEncoder().encode('data: ' + JSON.stringify(data) + '\n\n') }); }
  close() { this.deliver({ done: true }); }
}

function page({ deferAbort = false, sessionReplies = [] } = {}) {
  const elements = {
    'message-input': new Element(), 'btn-send': new Element('send-btn'),
    'btn-stop': new Element('stop-btn'), 'reasoning-toggle': { checked: true }, 'speech-voice': { value: '' },
  };
  elements['message-input'].value = '';
  const assistantBubbles = [], userBubbles = [], calls = [], streams = [], alerts = [], notes = [], phone = { said: [] };
  const frames = new Map();
  let frameId = 0;
  const container = new Element();
  const context = vm.createContext({
    AbortController, DOMException, TextDecoder, Promise, Map,
    isGenerating: false, currentLoadedModel: 'fixture', currentArchitecture: 'qwen35',
    currentSessionId: 'chat-session', DEFAULT_SESSION_ID: '__default__',
    chatHistory: [], pendingAttachments: [], activeImageEditTarget: null, pendingUploadCount: 0,
    needsCacheReset: false, shouldAutoScroll: true, serverDefaultMaxTokens: 64,
    selectedSkills: [], VIDEO_ARCHITECTURES: new Set(['wan']), editOriginalHtml: new Map(),
    messageInput: elements['message-input'], attachmentsDiv: new Element(), chatContainer: container,
    document: { getElementById: id => elements[id], createElement: () => new Element() },
    console, alert: value => alerts.push(value),
    requestAnimationFrame: action => { frames.set(++frameId, action); return frameId; },
    cancelAnimationFrame: id => frames.delete(id),
    scrollChatToBottom() {}, renderMarkdown: (element, content) => { element.textContent = content; },
    clearCurrentActivity() {}, updateToolProgress() {}, appendArtifactFiles() {}, renderEmptyState: () => container.appendChild(new Element('empty-state')),
    describeAttachments: () => 'Use these files', isImageModel: () => false,
    // No call, no speech, no reasoning effort and no MCP servers.
    activeCall: null, currentVideoCaps: null, currentEffortCaps: null, effortRequestField: () => null, mcpRoster: [], mcpExcluded: new Set(), mcpSelection: () => [],
    speechRequested: () => false, primeSpeechPlayback: () => null, releaseSpeechPlayback() {}, wakeSpeechPlayback() {}, setSpeechSession() {},
    // A call, whose page is all that the tests of calls need.
    currentCallCaps: { agent: true }, activeLiveSpeech: null, updateCallControl() {}, addCallNote: text => notes.push(text), uploadUrlForAttachment: att => '/uploads/' + att.file,
    window: { TensorSharpVoice: { progress: voice.window.TensorSharpVoice.progress, call: chat => Object.assign(phone, { chat, say: (...given) => phone.said.push(given), hangUp: () => { chat.changed(false, null); } }) } },
    addUserBubble(content, attachments, index) {
      userBubbles.push({ content, attachments, index });
      const root = container.appendChild(new Element('message user'));
      root.appendChild(new Element('bubble-text')).textContent = content;
      root.entry = context.chatHistory[index];
      root.dataset.idx = index;
      return root;
    },
    addAssistantBubble() {
      const root = new Element('message assistant');
      const bubble = root.appendChild(new Element('bubble'));
      bubble.appendChild(new Element('bubble-text'));
      bubble.appendChild(new Element('stats'));
      bubble.appendChild(new Element('typing-indicator'));
      container.appendChild(root);
      assistantBubbles.push(root);
      return root;
    },
    fetch: async (url, options = {}) => {
      calls.push({ url, ...options, payload: options.body && JSON.parse(options.body) });
      if (url === '/api/chat') {
        const stream = new Stream(options.signal, deferAbort);
        streams.push(stream);
        return { ok: true, status: 200, body: { getReader: () => stream } };
      }
      if (url === '/api/sessions') {
        const reply = sessionReplies.shift() || { sessionId: 'new-session' };
        return { ok: true, json: async () => await reply };
      }
      return { ok: true, json: async () => ({}) };
    },
  });
  vm.runInContext(section('async function sendMessage()', 'async function runImageEdit('), context);
  vm.runInContext(section('async function requestAssistantResponse(', 'function describeAttachments()'), context);
  vm.runInContext(section('async function createSession(', 'let uploadQueue ='), context);
  vm.runInContext(section('function startCall()', 'function addCallNote('), context);
  vm.runInContext(section("messageInput.addEventListener('keydown'", "document.getElementById('btn-clear')"), context);
  return {
    context, elements, assistantBubbles, userBubbles, calls, streams, alerts, frames, container, notes, phone,
    /** Begins a call, and gives the chat as the call has it. */
    call() { context.startCall(); return phone.chat; },
    /** The messages as they stand in the page: what they say, and the numbers they are known by. */
    get shown() { return container.children.filter(child => child.className.startsWith('message')).map(child => child.querySelector('.bubble-text').textContent); },
    get numbers() { return container.children.filter(child => child.entry).map(child => context.chatHistory.indexOf(child.entry) === child.dataset.idx); },
    read: expression => vm.runInContext(expression, context),
    get history() { return JSON.parse(JSON.stringify(context.chatHistory)); },
    get requests() { return calls.filter(call => call.url === '/api/chat').map(call => call.payload); },
    submit(content) { elements['message-input'].value = content; return context.sendMessage(); },
    paint() { const callbacks = [...frames.values()]; frames.clear(); callbacks.forEach(callback => callback()); },
  };
}

async function settle() { await new Promise(setImmediate); }

function complete(stream, token = 'Finished') {
  stream.frame({ token });
  stream.frame({ done: true, sessionId: 'chat-session', tokenCount: 2, elapsed: 1, tokPerSec: 2 });
  stream.close();
}

test('Send stays available while reasoning, preserving partial output before steering', async () => {
  const ui = page();
  const first = ui.submit('Explain the design');
  await settle();
  ui.streams[0].frame({ thinking: 'Considering several designs.' });
  ui.streams[0].frame({ token: 'The first design' });
  await settle();
  assert.match(ui.elements['btn-send'].title, /steer/);
  assert.equal(ui.elements['btn-send'].className, 'send-btn');
  assert.equal(ui.elements['btn-stop'].hidden, false);
  assert.equal(ui.elements['message-input'].style.paddingRight, '148px');
  const second = ui.submit('Focus on concurrency');
  await settle();
  assert.equal(ui.streams[0].signal.aborted, true);
  assert.equal(ui.requests.length, 2);
  assert.deepEqual(ui.requests[1].messages, [
    { role: 'user', content: 'Explain the design' },
    { role: 'assistant', content: 'The first design', thinking: 'Considering several designs.' },
    { role: 'user', content: 'Focus on concurrency' },
  ]);
  assert.equal(ui.requests[1].replaceActive, true);
  assert.equal(ui.requests[1].sessionId, 'chat-session');
  assert.equal(ui.requests[1].newChat, undefined, 'steering preserves normal KV reuse');
  assert.equal(ui.assistantBubbles[0].querySelector('.bubble-text').textContent, 'The first design');
  assert.equal(ui.assistantBubbles[0].querySelector('.stats').textContent, 'Steered by new prompt');
  assert.equal(ui.frames.size, 0, 'pending paint of the interrupted reply was canceled');
  complete(ui.streams[1], 'Use a serialized queue.');
  await Promise.all([first, second]);
  assert.equal(ui.history.at(-1).content, 'Use a serialized queue.');
  assert.equal(ui.elements['btn-stop'].hidden, true);
  assert.equal(ui.elements['message-input'].style.paddingRight, '');
});

test('rapid guidance is ordered, coalesced, and ignores frames arriving after cancellation', async () => {
  const ui = page({ deferAbort: true });
  const first = ui.submit('Initial prompt');
  await settle();
  ui.streams[0].frame({ thinking: 'Planning' });
  await settle();
  const second = ui.submit('Use a short answer');
  const third = ui.submit('Include one example');
  assert.equal(ui.requests.length, 1, 'successor waits for partial-history finalization');
  ui.streams[0].frame({ token: 'STALE CONTENT', done: true, sessionId: 'stale-session' });
  await settle();
  assert.equal(ui.requests.length, 2);
  assert.deepEqual(ui.requests[1].messages.map(message => message.content), ['Initial prompt', '', 'Use a short answer', 'Include one example']);
  assert.equal(ui.requests[1].messages[1].thinking, 'Planning');
  assert.equal(ui.context.currentSessionId, 'chat-session');
  assert.equal(ui.requests[1].messages.some(message => message.content.includes('STALE')), false);
  complete(ui.streams[1]);
  await Promise.all([first, second, third]);
});

test('Stop after accepted guidance preserves the guidance and suppresses its restart', async () => {
  const ui = page({ deferAbort: true });
  const first = ui.submit('Initial prompt');
  await settle();
  ui.streams[0].frame({ token: 'Partial answer' });
  await settle();
  const next = ui.submit('Make it shorter');
  ui.context.abortGeneration();
  ui.streams[0].close();
  await Promise.all([first, next]);
  assert.equal(ui.requests.length, 1);
  assert.deepEqual(ui.history.map(message => message.content), ['Initial prompt', 'Partial answer', 'Make it shorter']);
  assert.equal(ui.assistantBubbles[0].querySelector('.stats').textContent, 'Stopped by user');
  assert.equal(ui.elements['btn-stop'].hidden, true);
  const resumed = ui.submit('Please continue');
  await settle();
  assert.equal(ui.requests.length, 2);
  complete(ui.streams[1]);
  await resumed;
});

test('New Chat discards interrupted history and queued steering before creating its session', async () => {
  const ui = page({ deferAbort: true });
  const first = ui.submit('Old prompt');
  await settle();
  ui.streams[0].frame({ token: 'Old answer' });
  await settle();
  const steering = ui.submit('Old guidance');
  const clear = ui.context.clearChat();
  ui.streams[0].frame({ token: 'Stale answer' });
  await Promise.all([first, steering, clear]);
  assert.deepEqual(ui.history, []);
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.context.currentSessionId, 'new-session');
  assert.ok(ui.container.querySelector('.empty-state'), 'queued worker must preserve the empty state');
  assert.equal(ui.calls.find(call => call.method === 'DELETE').url, '/api/sessions/chat-session');
  const next = ui.submit('Fresh prompt');
  await settle();
  assert.deepEqual(ui.requests[1].messages, [{ role: 'user', content: 'Fresh prompt' }]);
  assert.equal(ui.requests[1].sessionId, 'new-session');
  complete(ui.streams[1]);
  await next;
});

test('a new prompt during New Chat session setup waits and uses the new session', async () => {
  let releaseSession;
  const ui = page({ sessionReplies: [new Promise(resolve => { releaseSession = resolve; })] });
  const clear = ui.context.clearChat();
  await settle();
  const next = ui.submit('Use the new chat');
  await settle();
  assert.equal(ui.requests.length, 0);
  releaseSession({ sessionId: 'created-session' });
  await clear;
  await settle();
  assert.equal(ui.requests[0].sessionId, 'created-session');
  complete(ui.streams[0]);
  await next;
});

test('late session creation is disposed after New Chat and cannot replace the current session', async () => {
  let releaseSession;
  const ui = page({ sessionReplies: [new Promise(resolve => { releaseSession = resolve; }), { sessionId: 'current-session' }] });
  ui.context.currentSessionId = null;
  const creating = ui.context.createSession();
  const clear = ui.context.clearChat();
  await settle();
  await clear;
  releaseSession({ sessionId: 'obsolete-session' });
  await creating;
  assert.equal(ui.context.currentSessionId, 'current-session');
  assert.ok(ui.calls.some(call => call.url === '/api/sessions/obsolete-session' && call.method === 'DELETE'));
});

test('startup and first prompt share one pending session creation, even with steering', async () => {
  let releaseSession;
  const ui = page({ sessionReplies: [new Promise(resolve => { releaseSession = resolve; })] });
  ui.context.currentSessionId = null;
  const creating = ui.context.createSession();
  const first = ui.submit('Initial prompt');
  await settle();
  const steering = ui.submit('Guidance during startup');
  assert.equal(ui.calls.filter(call => call.url === '/api/sessions').length, 1);
  releaseSession({ sessionId: 'shared-session' });
  await creating;
  await settle();
  assert.equal(ui.requests.length, 1, 'canceled initial request cannot start inference after session setup');
  assert.equal(ui.requests[0].sessionId, 'shared-session');
  assert.deepEqual(ui.requests[0].messages.map(message => message.content), ['Initial prompt', 'Guidance during startup']);
  complete(ui.streams[0]);
  await Promise.all([first, steering]);
});

test('Enter submits guidance while generating, but IME composition, repeats and Shift+Enter do not', async () => {
  const ui = page();
  const first = ui.submit('Initial prompt');
  await settle();
  const key = ui.elements['message-input'].listeners.keydown;
  ui.elements['message-input'].value = 'Guidance';
  for (const options of [{ isComposing: true }, { keyCode: 229 }, { repeat: true }, { shiftKey: true }]) {
    key({ key: 'Enter', preventDefault() {}, ...options });
  }
  assert.equal(ui.streams[0].signal.aborted, false);
  key({ key: 'Enter', preventDefault() {} });
  await settle();
  assert.equal(ui.requests.length, 2);
  assert.equal(ui.requests[1].messages.at(-1).content, 'Guidance');
  complete(ui.streams[1]);
  await first;
});

test('edits and reverts cannot mutate a reply while guidance is being applied', async () => {
  const ui = page();
  const first = ui.submit('Initial prompt');
  await settle();
  ui.context.revertFrom(0);
  ui.context.startEdit(0);
  await ui.context.submitEdit(0);
  assert.deepEqual(ui.history, [{ role: 'user', content: 'Initial prompt' }]);
  complete(ui.streams[0]);
  await first;
});

test('a call follows the reply that is being written, whoever has asked for it', async () => {
  const ui = page();
  const first = ui.submit('Explain the design');
  await settle();
  const chat = ui.call(), turn = chat.working();
  assert.equal(chat.working(), turn);
  assert.deepEqual([turn.asked.content, turn.request, turn.session], ['Explain the design', 'Explain the design', 'chat-session']);
  assert.ok(Date.now() - turn.since < 60000);
  complete(ui.streams[0], 'Use a queue.');
  await first;
  assert.equal((await turn.finished).answer, 'Use a queue.');
  assert.equal(chat.working(), null);

  const second = ui.context.submitMessages([{ message: { role: 'user', content: 'Make a page' }, displayText: 'Make a page', attachments: [] }]);
  await settle();
  const cut = chat.working().finished;
  ui.streams[1].frame({ token: 'Here it' });
  ui.streams[1].frame({ done: true, truncated: true, tokenCount: 2, elapsed: 1, tokPerSec: 2 });
  ui.streams[1].close();
  await second;
  assert.deepEqual({ ...await cut }, { answer: 'Here it', cut: true }, 'what was cut is not told as finished');

  const third = ui.context.submitMessages([{ message: { role: 'user', content: '[File: a.txt]\nMany words\n[End of file]\n\nShorten it' }, displayText: 'Shorten it', attachments: [] }]);
  await settle();
  assert.equal(chat.working().request, 'Shorten it');
  ui.streams[2].frame({ done: true, error: 'The disk is full.' });
  ui.streams[2].close();
  const failed = chat.working().finished;
  await third;
  assert.equal((await failed).error, 'The disk is full.');
});

test('a call knows which steps the reply has taken, and what it is doing now', async () => {
  const ui = page();
  const first = ui.submit('Count to 300 in a script');
  await settle();
  const turn = ui.call().working(), frames = async (...all) => { all.forEach(frame => ui.streams[0].frame(frame)); await settle(); await settle(); return Object.values(turn.progress.told()); };
  assert.match((await frames({ tool_progress: 'writing', tool: 'write_file', text: '{"path":' })).join(), /^nothing yet,.*has not begun: write file$/);
  await frames({ tool_progress: 'running', tool: 'write_file', detail: 'count.py' }, { skill_step: 'write_file', agent_id: '/root', ok: true }, { tool_progress: 'finished', tool: 'write_file' });
  assert.match((await frames({ tool_progress: 'running', tool: 'shell', detail: 'python count.py', seconds: 3 })).join(), /^write file: count\.py,running this, for 3 seconds.*: shell: python count\.py$/);
  complete(ui.streams[0]);
  await first;
});

test('what the agent is asked for on a call is in the chat at once, and has its answer behind it', async () => {
  const ui = page();
  const chat = ui.call();
  chat.caption('user').set('Compare the flights, please.', true);
  const flights = chat.show('Compare the flights');
  chat.ask(flights);
  await settle();
  assert.deepEqual(ui.requests[0].messages, [
    { role: 'user', content: 'Compare the flights, please.', call: 'said' }, { role: 'user', content: 'Compare the flights', call: 'task' }]);
  chat.caption('assistant').set('I am on it.', true);
  const hotel = chat.show('Find a hotel');
  chat.caption('assistant').set('That comes next.', true);
  assert.deepEqual(ui.shown, ['Compare the flights, please.', 'Compare the flights', '', 'I am on it.', 'Find a hotel', 'That comes next.']);
  assert.equal(ui.streams[0].signal.aborted, false, 'the reply that is being written goes on');
  complete(ui.streams[0], 'The first is the cheapest.');
  await settle();
  chat.ask(hotel);
  await settle();
  assert.deepEqual(ui.requests[1].messages.map(message => message.content),
    ['Compare the flights, please.', 'Compare the flights', 'The first is the cheapest.', 'I am on it.', 'Find a hotel'], 'what was said later is no part of it');
  complete(ui.streams[1], 'There is one by the river.');
  await settle();
  const all = ['Compare the flights, please.', 'Compare the flights', 'The first is the cheapest.', 'I am on it.', 'Find a hotel', 'There is one by the river.', 'That comes next.'];
  assert.deepEqual(ui.history.map(message => message.content), all);
  assert.deepEqual(ui.shown, all);
  assert.ok(ui.numbers.every(Boolean));
});

test('what the agent has read while it worked stands before its answer, also when that came first', async () => {
  for (const late of [false, true]) {
    const ui = page();
    const chat = ui.call();
    chat.ask(chat.show('Compare the flights'));
    await settle();
    const turn = chat.working();
    chat.caption('user').set('And the trains!', true);
    const trains = chat.show('The trains as well');
    if (late) { complete(ui.streams[0], 'The train is the cheapest.'); await settle(); }
    chat.told(turn, trains);
    if (!late) { complete(ui.streams[0], 'The train is the cheapest.'); await settle(); }
    const all = ['Compare the flights', 'The trains as well', 'The train is the cheapest.', 'And the trains!'];
    assert.deepEqual(ui.history.map(message => message.content), all);
    assert.deepEqual(ui.shown, all);
    assert.ok(ui.numbers.every(Boolean));
    assert.equal(ui.requests.length, 1);
  }
});

test('what is typed during a call is shown and said on it, and is an ordinary message where nobody has answered it', async () => {
  const ui = page();
  const first = ui.submit('Initial prompt');
  await settle();
  ui.streams[0].frame({ token: 'Partial answer' });
  const chat = ui.call();
  await ui.submit('Are you there?');
  ui.context.pendingAttachments = [{ mediaType: 'image', file: 'a.png' }];
  await ui.submit('');
  ui.context.pendingAttachments = [{ mediaType: 'text', file: 'b.txt', fileName: 'b.txt', textContent: 'Many words' }];
  await ui.submit('Shorten it');
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.streams[0].signal.aborted, false);
  assert.deepEqual(ui.shown.slice(-3), ['Are you there?', '', 'Shorten it']);
  const [there, picture, text] = ui.phone.said;
  assert.deepEqual([there[0], [...there[2]], there[3]], ['Are you there?', [], false]);
  assert.deepEqual([picture[0], [...picture[2]], picture[3]], ['', ['/uploads/a.png'], false]);
  assert.deepEqual([text[0], [...text[2]], text[3]], ['Shorten it', [], true]);
  assert.ok(ui.phone.said.every(([, message], i) => message === ui.context.chatHistory[1 + i] && message.call === 'said'));

  ui.context.activeCall.hangUp();
  chat.unheard([there[1], picture[1], text[1]]);
  await settle();
  assert.equal(ui.streams[0].signal.aborted, true, 'it guides the reply that is being written, as ever');
  assert.deepEqual(ui.requests[1].messages, [
    { role: 'user', content: 'Initial prompt' }, { role: 'assistant', content: 'Partial answer' }, { role: 'user', content: 'Are you there?' },
    { role: 'user', content: 'Use these files', imagePaths: ['a.png'], stillImagePaths: ['a.png'], attachments: [{ file: 'a.png', fileName: 'a.png', mediaType: 'image' }] },
    { role: 'user', content: '[File: b.txt]\nMany words\n[End of file]\n\nShorten it', textFilePaths: ['b.txt'], textFileNames: ['b.txt'],
      attachments: [{ file: 'b.txt', fileName: 'b.txt', mediaType: 'text' }] }]);
  complete(ui.streams[1], 'Yes.');
  await first;
  await settle();
  assert.equal(ui.history.length, 6);
  assert.ok(ui.container.children.every(child => !child.className.includes('call-')));
});

test('what nobody has answered on a call has one answer together with what the agent was asked for behind it', async () => {
  const ui = page();
  const chat = ui.call();
  await ui.submit('Good morning.');
  ui.context.pendingAttachments = [{ mediaType: 'text', file: 'b.txt', fileName: 'b.txt', textContent: 'Many words' }];
  await ui.submit('Shorten it');
  const [morning, text] = ui.phone.said.map(([, message]) => message);
  chat.ask(chat.show('Shorten it', text));
  await settle();
  ui.context.activeCall.hangUp();
  chat.unheard([morning]);
  await settle();
  assert.deepEqual(ui.requests.map(request => request.messages.map(message => message.call)), [['said', 'task'], [undefined, 'task']]);
  complete(ui.streams[1], 'Good morning! It is short.');
  await settle();
  assert.deepEqual(ui.shown, ['Good morning.', 'Shorten it', 'Interrupted by new prompt.', 'Good morning! It is short.']);
});

test('messages keep their numbers when one of a call turns out to be empty', async () => {
  const ui = page();
  const chat = ui.call();
  chat.caption('user').set('Hello', true);
  const nothing = chat.caption('user');
  chat.caption('assistant').set('Hello! How can I help?', true);
  chat.show('Compare the flights');
  nothing.set('', true);
  assert.deepEqual(ui.shown, ['Hello', 'Hello! How can I help?', 'Compare the flights']);
  assert.deepEqual(ui.container.children.map(child => child.dataset.idx), [0, 1, 2]);
});

test('a call is shown in the order in which it was said: what follows the user\'s words waits until there are some', async () => {
  assert.match(html, /\.message\.wordless, \.message\.wordless ~ \* \{ display: none !important; \}/);
  const ui = page(), chat = ui.call();
  const is = (child, name) => child.className.split(' ').includes(name);
  // (As that rule has it.)
  const shown = () => ui.container.children.filter((child, at, all) => !all.slice(0, at + 1).some(one => is(one, 'wordless')))
    .map(child => child.querySelector('.bubble-text').textContent);
  const first = chat.caption('user'), reply = chat.caption('assistant');
  reply.set('I am on it.', true);
  assert.deepEqual(shown(), []);
  first.set('Compare the', false);
  assert.deepEqual(shown(), ['Compare the', 'I am on it.']);
  first.set('Compare the flights to Rome', true);
  ui.context.addCallMessage({ role: 'user', content: '', call: 'said' }); // (a picture that was sent without a word)
  const noise = chat.caption('user');
  chat.caption('assistant').set('Nothing yet.', true);
  assert.deepEqual(shown(), ['Compare the flights to Rome', 'I am on it.', '']);
  noise.set('', true);
  assert.deepEqual(shown(), ['Compare the flights to Rome', 'I am on it.', '', 'Nothing yet.']);
  assert.deepEqual(ui.history.map(message => message.content), ['Compare the flights to Rome', 'I am on it.', '', 'Nothing yet.']);
});

test('New Chat takes along what still waits on a call', async () => {
  const ui = page({ deferAbort: true });
  const chat = ui.call();
  chat.ask(chat.show('Compare the flights'));
  await settle();
  const turn = chat.working(), typed = { role: 'user', content: 'Are you there?', call: 'said' };
  ui.context.addCallMessage(typed);
  const clear = ui.context.clearChat();
  assert.equal(chat.working(), null);
  assert.equal(chat.show('Find a hotel'), null);
  chat.ask(typed);
  chat.unheard([typed]);
  chat.told(turn, typed);
  ui.streams[0].close();
  await clear;
  assert.equal((await turn.finished).stopped, true);
  assert.deepEqual(ui.history, []);
  assert.equal(ui.requests.length, 1);
  assert.deepEqual(ui.container.children.map(child => child.className), ['empty-state']);
});

test('the WebUX controls expose Send and Stop as separate accessible actions', () => {
  assert.match(html, /id="btn-stop"[^>]*onclick="abortGeneration\(\)"[^>]*aria-label="Stop generating"/);
  assert.match(html, /id="btn-send"[^>]*onclick="sendMessage\(\)"[^>]*aria-label="Send message"/);
});
