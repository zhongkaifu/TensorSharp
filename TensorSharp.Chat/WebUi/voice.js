// Copyright (c) Zhongkai Fu. Licensed under the BSD-3-Clause license.
// Speech in the pages of TensorSharp.Server.Host and TensorAgent: the microphone, the voices a user makes from recordings, and calls.
(function () {
  'use strict';
  function tr(key, fallback, params) {
    const i18n = window.TensorSharpI18n;
    if (i18n && typeof i18n.t === 'function') return i18n.t(key, fallback, params);
    return String(fallback).replace(/\{(\w+)\}/g, (all, k) => params && Object.prototype.hasOwnProperty.call(params, k) ? String(params[k]) : all);
  }
  function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
  function button(text, action, cls) { const b = el('button', cls, text); b.type = 'button'; b.addEventListener('click', action); return b; }

  // ---------------------------------------------------------------- the microphone

  // A worklet: a page that is busy drawing an answer loses none of what is said. It hands over 20 ms at a time.
  const CAPTURE = `registerProcessor('ts-capture', class extends AudioWorkletProcessor {
    constructor() { super(); this.piece = new Float32Array(Math.round(sampleRate / 50)); this.held = 0; }
    process(inputs) {
      const heard = inputs[0][0];
      for (let at = 0; heard && at < heard.length;) {
        const some = Math.min(heard.length - at, this.piece.length - this.held);
        this.piece.set(heard.subarray(at, at + some), this.held);
        at += some; this.held += some;
        if (this.held === this.piece.length) { this.port.postMessage(this.piece.slice()); this.held = 0; }
      }
      return true;
    }
  });`;

  /**
   * Why this page cannot listen, or null. A browser gives a page the microphone only at localhost or over HTTPS, and an app's web view maybe not even
   * there (`none` says so); an app may have one of its own (ownLine).
   */
  function whyDeaf(own, none = tr('voice.noRecording', 'This app cannot record here. Choose a recording instead.')) {
    return own || navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.AudioWorkletNode ? null
      : window.isSecureContext ? none : tr('voice.noMicrophone', 'The browser lets a page use the microphone only at localhost or over HTTPS.');
  }

  /** A recording begins, or has ended. Nothing may sound into it: the page speaks no reply meanwhile, and leaves the audio to the microphone. */
  function recording(on) {
    if (on) document.querySelectorAll('audio, video').forEach(player => player.pause());
    document.dispatchEvent(new CustomEvent('ts-recording', { detail: on }));
  }

  /** Adds a worklet's code, one of the texts here, to a context. */
  async function teach(context, worklet) {
    // (Not from a blob: address. For one, WebKit has the worklet wait for the page, and when the page starts the sound just then it waits for the
    // worklet: now and then the whole page stood still at the beginning of a call.)
    await context.audioWorklet.addModule('data:text/javascript,' + encodeURIComponent(worklet));
  }

  /**
   * Listens until close(): heard(samples) is called with each 20 ms, mono at `rate`; mute(on) leaves silence of it. ended() is called when the microphone
   * is gone. `sound` says what the browser may do to it (echoCancellation, noiseSuppression, autoGainControl); `within` is the context to do it in, or none:
   * one of its own. An error that is `final` is there until the user does something about it.
   */
  async function listen(heard, sound, ended, within) {
    const deaf = whyDeaf();
    if (deaf) throw new Error(deaf);
    const stream = await navigator.mediaDevices.getUserMedia({ audio: Object.assign({ channelCount: 1 }, sound) }).catch(e => {
      const refused = e && e.name === 'NotAllowedError';
      throw Object.assign(new Error(refused ? tr('voice.microphoneRefused', 'The microphone is not allowed. Allow it for this page and try again.')
        : e && e.name === 'NotFoundError' ? tr('voice.microphoneMissing', 'No microphone was found.')
          : tr('voice.microphoneFailed', 'The microphone could not be used: {error}', { error: (e && e.message) || e })), { final: refused });
    });
    let context = within || null, source = null, node = null;
    const close = () => {
      stream.getTracks().forEach(track => track.stop());
      if (source) { source.disconnect(); node.disconnect(); }
      if (context && context !== within && context.state !== 'closed') context.close().catch(() => {});
    };
    try {
      if (!context) context = new (window.AudioContext || window.webkitAudioContext)();
      if (!context.tsCaptures) { await teach(context, CAPTURE); context.tsCaptures = true; }
      node = new AudioWorkletNode(context, 'ts-capture', { numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit' });
      node.port.onmessage = message => heard(message.data);
      source = context.createMediaStreamSource(stream);
      source.connect(node);
      // (A node that leads nowhere is not run by every browser; this one is silent.)
      node.connect(context.destination);
      // (While a phone call or Siri has the audio it does not resume: the microphone is not to stay on for that.)
      if (context.state !== 'running') await Promise.race([context.resume(), new Promise((_, reject) => setTimeout(() =>
        reject(new Error(tr('voice.microphoneFailed', 'The microphone could not be used: {error}', { error: context.state }))), 5000))]);
      const track = stream.getAudioTracks()[0];
      track.onended = () => { close(); if (ended) ended(); };
      return { rate: context.sampleRate, mute: on => { track.enabled = !on; }, close };
    } catch (e) { close(); throw e; }
  }

  /** Pieces of samples as a WAV file. */
  function wav(pieces, rate) {
    const count = pieces.reduce((sum, piece) => sum + piece.length, 0), bytes = new DataView(new ArrayBuffer(44 + 2 * count));
    const text = (at, value) => { for (let i = 0; i < value.length; i++) bytes.setUint8(at + i, value.charCodeAt(i)); };
    text(0, 'RIFF'); bytes.setUint32(4, 36 + 2 * count, true); text(8, 'WAVEfmt '); bytes.setUint32(16, 16, true);
    bytes.setUint16(20, 1, true); bytes.setUint16(22, 1, true); bytes.setUint32(24, rate, true); bytes.setUint32(28, 2 * rate, true);
    bytes.setUint16(32, 2, true); bytes.setUint16(34, 16, true); text(36, 'data'); bytes.setUint32(40, 2 * count, true);
    let at = 44;
    for (const piece of pieces)
      for (const v of piece) { bytes.setInt16(at, Math.max(-32768, Math.min(32767, Math.round(v * 32768))), true); at += 2; }
    return new Blob([bytes.buffer], { type: 'audio/wav' });
  }

  // ---------------------------------------------------------------- voices made from recordings

  let open = null;

  /**
   * The dialog of the user's voices. `cloning` is what /api/models says of them (speechOutput.cloning: leastSeconds, mostSeconds, voices);
   * changed(speechOutput, made) is called with what the host says after each change, and the name of a voice that was made; `own` is an app's own microphone.
   */
  function voices(cloning, changed, own) {
    if (open) open.close();
    const cover = el('div', 'ts-voice'), panel = el('div', 'ts-voice-panel'), returnTo = document.activeElement;
    cover.setAttribute('role', 'dialog'); cover.setAttribute('aria-modal', 'true'); cover.setAttribute('aria-labelledby', 'ts-voice-title');
    const title = el('h2', '', tr('voice.title', 'Voices from recordings')); title.id = 'ts-voice-title';
    const list = el('div', 'ts-voice-list');
    const name = el('input'); name.type = 'text'; name.maxLength = 40; name.autocomplete = 'off';
    const named = el('label', 'ts-voice-field', tr('voice.name', 'Name')); named.append(name);
    const consent = el('input'); consent.type = 'checkbox';
    const agreed = el('label', 'ts-voice-check'); agreed.append(consent, el('span', '', tr('voice.consent', 'This is my own voice, or its speaker has allowed me to use it.')));
    const file = el('input'); file.type = 'file'; file.accept = 'audio/*'; file.hidden = true;
    const played = el('audio'); played.controls = true; played.hidden = true;
    const status = el('p', 'ts-voice-status'); status.setAttribute('role', 'status');
    let sample = null, microphone = null, pieces = [], busy = false, closed = false;
    const say = (text, error) => { status.textContent = text || ''; status.dataset.error = String(!!error); };

    const seconds = () => microphone ? pieces.reduce((sum, piece) => sum + piece.length, 0) / microphone.rate : 0;
    const paint = () => {
      record.textContent = microphone ? tr('voice.stop', '■ Stop · {seconds} s', { seconds: Math.floor(seconds()) }) : tr('voice.record', '● Record');
      record.disabled = busy; choose.disabled = busy || !!microphone;
      make.disabled = busy || !!microphone || !sample || !name.value.trim() || !consent.checked;
      list.querySelectorAll('button').forEach(remove => { remove.disabled = busy; });
    };
    const take = blob => {
      if (played.src) URL.revokeObjectURL(played.src);
      sample = blob; played.src = URL.createObjectURL(blob); played.hidden = false;
    };
    const stop = () => {
      if (!microphone) return;
      const { rate, close } = microphone;
      close(); microphone = null; recording(false);
      if (!closed && pieces.length) take(wav(pieces, rate));
      pieces = [];
    };
    const record = button('', async () => {
      if (microphone) { stop(); paint(); return; }
      say('');
      busy = true; pieces = []; paint();
      recording(true);
      try {
        // What a browser does to a call's sound changes the voice. Only its noise suppression is worth that: the noise of a
        // microphone costs the voice more of its likeness.
        const take = heard => {
          if (!microphone) return;
          pieces.push(heard);
          if (seconds() >= cloning.mostSeconds) stop();
          paint();
        };
        const listening = await (own ? ownLine(own + '&raw=1', () => {}).listen(take) : listen(take, { echoCancellation: false, noiseSuppression: true, autoGainControl: false }));
        if (closed) listening.close(); else microphone = listening;
      } catch (e) { say(e.message || String(e), true); }
      if (!microphone) recording(false);
      busy = false; paint();
    });
    const choose = button(tr('voice.choose', 'Choose a recording…'), () => file.click());
    file.addEventListener('change', () => { if (file.files[0]) { say(''); take(file.files[0]); } file.value = ''; paint(); });
    name.addEventListener('input', paint); consent.addEventListener('change', paint);

    async function send(path, options) {
      const response = await fetch(path, options), text = await response.text();
      let answer; try { answer = JSON.parse(text); } catch (e) { answer = {}; }
      if (!response.ok) throw new Error(answer.error || answer.Error || text.slice(0, 300) || response.statusText);
      return answer.speechOutput;
    }
    async function change(path, options, made) {
      busy = true; say(made ? tr('voice.making', 'Making the voice…') : ''); paint();
      try {
        const speech = await send(path, options);
        cloning = speech.cloning || cloning;
        if (made) { sample = null; name.value = ''; consent.checked = false; played.hidden = true; say(tr('voice.made', '“{name}” is ready.', { name: made })); }
        fill(); changed(speech, made);
      } catch (e) { say(e.message || String(e), true); }
      busy = false; paint();
    }
    function fill() {
      list.replaceChildren(...cloning.voices.map(voice => {
        const line = el('div', 'ts-voice-line'); let asked = 0;
        // (In Safari a click gives a button no focus that it could lose: the question is over after a while, too.)
        const unask = () => { clearTimeout(asked); asked = 0; remove.textContent = tr('voice.delete', 'Delete'); };
        const remove = button(tr('voice.delete', 'Delete'), () => {
          if (!asked) { asked = setTimeout(unask, 5000); remove.textContent = tr('voice.deleteForGood', 'Delete for good?'); return; }
          change('/api/voices/' + encodeURIComponent(voice), { method: 'DELETE' });
        }, 'ts-voice-delete');
        remove.addEventListener('blur', unask);
        remove.setAttribute('aria-label', tr('voice.deleteNamed', 'Delete the voice “{name}”', { name: voice }));
        line.append(el('span', '', voice), remove);
        return line;
      }));
      list.hidden = !cloning.voices.length;
    }
    const make = button(tr('voice.make', 'Make the voice'), () => {
      const form = new FormData(), made = name.value.trim();
      form.append('name', made); form.append('consent', String(consent.checked));
      form.append('recording', sample, sample.name || 'recording.wav');
      change('/api/voices', { method: 'POST', body: form }, made);
    }, 'ts-voice-primary');

    function close() {
      if (closed) return;
      closed = true; stop();
      if (played.src) URL.revokeObjectURL(played.src);
      document.removeEventListener('keydown', key, true); cover.remove(); open = null;
      if (returnTo && returnTo.focus) returnTo.focus();
    }
    function key(event) {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); return; }
      if (event.key !== 'Tab') return;
      const stops = Array.from(panel.querySelectorAll('button, input, audio')).filter(n => !n.disabled && !n.hidden && n.getClientRects().length);
      const [first, last] = [stops[0], stops[stops.length - 1]];
      if (!panel.contains(document.activeElement) || document.activeElement === (event.shiftKey ? first : last)) { event.preventDefault(); (event.shiftKey ? last : first).focus(); }
    }
    cover.addEventListener('click', event => { if (event.target === cover && !microphone && !busy) close(); });
    document.addEventListener('keydown', key, true);

    const sources = el('div', 'ts-voice-row'); sources.append(record, choose, file, played);
    const actions = el('div', 'ts-voice-row ts-voice-actions'); actions.append(button(tr('voice.close', 'Close'), close), make);
    panel.append(title, list,
      el('p', 'ts-voice-hint', tr('voice.how', 'Replies and calls can have the voice of a recording: {least} to {most} seconds of one person speaking clearly, in a quiet room.',
        { least: cloning.leastSeconds, most: cloning.mostSeconds })),
      el('p', 'ts-voice-hint', tr('voice.example', 'You could read this: “After lunch the sun came out, so we walked along the river, bought two coffees and talked about where to go next summer.”')),
      sources, named, agreed, status, actions);
    cover.append(panel); document.body.append(cover);
    fill(); paint();
    open = { close };
    (whyDeaf(own) ? choose : record).focus();
    if (whyDeaf(own)) { record.hidden = true; say(whyDeaf(own)); }
    return open;
  }

  // ---------------------------------------------------------------- a call

  const RATE = 24000; // of the live conversation's sound, both ways
  const ENOUGH = 0.12; // seconds of an answer that have come when it begins, or goes on after a gap: the next piece may take that long
  const SOFT = 0.005; // seconds in which a voice that has nothing more to play for now falls silent, and begins again: cut off, it would click

  // The call's voice. It knows to the sample how much of each item was played: what the user did not hear was never said.
  const PLAY = `registerProcessor('ts-play', class extends AudioWorkletProcessor {
    constructor() {
      super();
      this.items = []; this.got = 0; this.told = 0; this.loud = 0; this.count = 0; this.waits = true; this.gain = 0;
      this.port.onmessage = ({ data }) => {
        if (data.clear) { this.clearing = data.clear; this.faded = 0; return; }
        this.got++;
        let item = this.items[this.items.length - 1];
        if (!item || item.id !== data.id) this.items.push(item = { id: data.id, pieces: [], at: 0, held: 0, played: 0, whole: false });
        if (data.samples) { item.pieces.push(data.samples); item.held += data.samples.length; } else item.whole = true;
      };
    }
    process(_, [[sound]]) {
      let at = 0;
      while (at < sound.length && this.items.length) {
        const item = this.items[0], last = this.items.length === 1 && !item.whole;
        if (this.waits && last && item.held < ${ENOUGH} * sampleRate) break;
        this.waits = false;
        if (!item.held) {
          if (last) { this.waits = true; break; }
          this.items.shift(); this.port.postMessage({ heard: item.id });
          continue;
        }
        const piece = item.pieces[0], some = Math.min(sound.length - at, piece.length - item.at);
        for (let i = 0; i < some; i++) {
          this.gain = Math.min(1, this.gain + 1 / (${SOFT} * sampleRate), last ? (item.held - i) / (${SOFT} * sampleRate) : 1);
          sound[at + i] = piece[item.at + i] * this.gain;
        }
        at += some; item.at += some; item.held -= some; item.played += some;
        if (item.at === piece.length) { item.pieces.shift(); item.at = 0; }
      }
      if (this.clearing) {
        const fade = 0.01 * sampleRate;
        for (let i = 0; i < sound.length; i++) sound[i] *= Math.max(0, 1 - this.faded++ / fade);
        if (this.faded >= fade || !this.items.length) {
          this.port.postMessage({ cleared: this.clearing, items: this.items.map(item => ({ id: item.id, seconds: item.played / sampleRate })) });
          this.items = []; this.clearing = 0; this.waits = true; this.gain = 0;
        }
      }
      for (const v of sound) this.loud += v * v;
      this.count += sound.length;
      if (this.count >= 0.05 * sampleRate) {
        const level = Math.sqrt(this.loud / this.count);
        if (level || this.level) this.port.postMessage({ level });
        this.level = level; this.loud = this.count = 0;
      }
      if (!this.items.length && this.told !== this.got) { this.told = this.got; this.waits = true; this.port.postMessage({ quiet: this.got }); }
      return true;
    }
  });`;

  /** Sound of one rate at another, piece by piece. (Through a filter: nothing above half the lower rate may fold back into it.) */
  function resampler(from, to) {
    if (from === to) return samples => samples;
    const divisor = (a, b) => b ? divisor(b, a % b) : a, shared = divisor(from, to), up = to / shared, down = from / shared;
    const band = Math.min(1, to / from), half = Math.ceil(16 / band);
    const filters = Array.from({ length: up }, (_, phase) => {
      const taps = Float32Array.from({ length: 2 * half }, (__, i) => {
        const x = i - half + 1 - phase / up, turn = Math.PI * 0.95 * band * x;
        return (x ? Math.sin(turn) / turn : 1) * (0.5 + 0.5 * Math.cos(Math.PI * x / half));
      }), sum = taps.reduce((a, b) => a + b);
      return taps.map(v => v / sum);
    });
    let held = new Float32Array(half - 1), at = 0, phase = 0;
    return samples => {
      const all = new Float32Array(held.length + samples.length), made = [];
      all.set(held); all.set(samples, held.length);
      while (at + 2 * half <= all.length) {
        const taps = filters[phase]; let sum = 0;
        for (let i = 0; i < taps.length; i++) sum += all[at + i] * taps[i];
        made.push(sum);
        phase += down; at += Math.floor(phase / up); phase %= up;
      }
      const done = Math.min(at, all.length);
      held = all.slice(done); at -= done;
      return Float32Array.from(made);
    };
  }

  /** Samples as PCM16, and back. */
  function toPcm(samples) {
    const view = new DataView(new ArrayBuffer(2 * samples.length));
    samples.forEach((v, i) => view.setInt16(2 * i, Math.max(-32768, Math.min(32767, Math.round(v * 32768))), true));
    return view.buffer;
  }
  function fromPcm(buffer) {
    const view = new DataView(buffer);
    return Float32Array.from({ length: view.byteLength >> 1 }, (_, i) => view.getInt16(2 * i, true) / 32768);
  }

  /** ... and in base64, as the live conversation's messages have them. */
  function toWire(samples) {
    const bytes = new Uint8Array(toPcm(samples));
    let text = '';
    for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return btoa(text);
  }
  const fromWire = audio => fromPcm(Uint8Array.from(atob(audio), c => c.charCodeAt(0)).buffer);

  /** How loud it is. */
  const loudnessOf = samples => Math.sqrt(samples.reduce((sum, v) => sum + v * v, 0) / (samples.length || 1));

  /** The loudspeaker of a call: begin(id), play(id, samples) and end(id) of each item. clear() stops, and resolves to the items that were not heard
   *  to their end, with the seconds that were. */
  async function speaker(context, changed) {
    await teach(context, PLAY);
    const node = new AudioWorkletNode(context, 'ts-play', { numberOfInputs: 0, outputChannelCount: [1] }), clearing = new Map();
    let sent = 0, clears = 0, resample = null, unheard = [];
    const post = message => { sent++; node.port.postMessage(message); };
    const self = {
      busy: false, level: 0,
      begin(id) { unheard.push(id); resample = resampler(RATE, context.sampleRate); },
      play(id, samples) { if (unheard.includes(id)) { self.busy = true; post({ id, samples: resample(samples) }); } },
      end(id) { if (unheard.includes(id)) post({ id }); },
      clear: () => new Promise(resolve => {
        const clear = ++clears, items = unheard;
        unheard = [];
        const cleared = played => resolve(items.map(id => played.find(item => item.id === id) || { id, seconds: 0 }));
        clearing.set(clear, cleared); node.port.postMessage({ clear });
        // (A context that the system has stopped answers nothing.)
        setTimeout(() => { if (clearing.delete(clear)) cleared([]); }, 500);
      }),
    };
    node.port.onmessage = ({ data }) => {
      if (data.level !== undefined) self.level = data.level;
      if (data.heard) unheard = unheard.filter(id => id !== data.heard);
      if (data.cleared && clearing.has(data.cleared)) { clearing.get(data.cleared)(data.items); clearing.delete(data.cleared); }
      if (data.quiet === sent) self.busy = false;
      changed();
    };
    node.connect(context.destination);
    return self;
  }

  /**
   * The microphone and the loudspeaker of a call: the browser's. To be made in a click, or it plays nothing.
   *   speaker()            the loudspeaker, as speaker() above makes it; changed() is called when it has got further
   *   listen(heard, ended) the microphone, as listen() makes it, at RATE
   *   late                 how much later than the page thinks something is heard, in seconds
   *   wake(), close()      sound that the system has stopped comes back; it is over
   */
  function browserLine(changed) {
    const context = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
    return {
      get late() { return context.outputLatency || context.baseLatency || 0; },
      speaker: () => speaker(context, changed),
      listen(heard, ended) {
        const resample = resampler(context.sampleRate, RATE);
        return listen(samples => heard(resample(samples)), { echoCancellation: true, noiseSuppression: true, autoGainControl: true }, ended, context);
      },
      wake() { if (context.state !== 'running') context.resume().catch(() => {}); },
      close() { context.close().catch(() => {}); },
    };
  }

  /** ... and an app's own, at `address`, where its web view gives the page none: one connection for both, on which the app says how many of the samples it was
   *  given were heard (CallSound.cs in TensorAgent). ended(error) is called with an error where there is no use in trying again. */
  function ownLine(address, changed) {
    const PIECE = RATE / 25, clearing = new Map();
    let socket = null, listens = false, silent = false, clears = 0, cleared = 0;
    // In samples since the last clear(): what there was to play, what the app was given of it, and what was heard.
    let made = 0, sent = 0, played = 0, items = [], waiting = [], levels = [];
    // When the loudspeaker has played what the app was given, by the clock. What the app says was heard comes later, by as much as the loudspeaker is behind: a voice that has run dry
    // would go on with each piece as it comes, and break off after each.
    let dry = 0;
    const give = () => {
      const last = items[items.length - 1], at = now();
      if (!listens || !waiting.length || at > dry - 0.01 && made - sent < ENOUGH * RATE && last && !last.whole) return;
      dry = Math.max(dry, at) + (made - sent) / RATE;
      waiting.splice(0).forEach(samples => socket.send(toPcm(samples)));
      sent = made;
    };
    const settle = () => {
      items = items.filter(item => !item.whole || item.to > played);
      voice.busy = played < made; voice.level = voice.busy && levels[Math.floor(played / PIECE)] || 0;
      changed();
    };
    const voice = {
      busy: false, level: 0,
      begin(id) { items.push({ id, from: made, to: made, whole: false }); },
      play(id, samples) {
        const item = items.find(it => it.id === id);
        if (!item) return;
        if (item.from === item.to) item.from = made;
        for (let at = 0; at < samples.length; at += PIECE) levels[Math.floor((made + at) / PIECE)] = loudnessOf(samples.subarray(at, at + PIECE));
        waiting.push(samples); item.to = made += samples.length; voice.busy = true;
        give();
      },
      end(id) {
        const item = items.find(it => it.id === id);
        if (item) { item.whole = true; give(); settle(); }
      },
      clear: () => new Promise(resolve => {
        const unheard = items, before = played, clear = ++clears;
        const tell = heard => resolve(unheard.map(({ id, from, to }) => ({ id, seconds: Math.max(0, Math.min(to, heard) - from) / RATE })));
        items = []; waiting = []; levels = []; made = sent = played = dry = 0;
        settle();
        if (!listens) { cleared = clear; tell(before); return; }
        clearing.set(clear, tell); socket.send(JSON.stringify({ clear }));
        setTimeout(() => { if (clearing.delete(clear)) tell(before); }, 500);
      }),
    };
    return {
      late: 0,
      speaker: async () => voice,
      listen: (heard, ended) => new Promise((resolve, reject) => {
        const at = new URL(address, location.href);
        at.protocol = at.protocol.replace('http', 'ws');
        const mine = socket = new WebSocket(at);
        let problem = null, closed = false;
        mine.binaryType = 'arraybuffer';
        mine.onmessage = ({ data }) => {
          if (mine !== socket) return;
          if (typeof data !== 'string') { const samples = fromPcm(data); heard(silent ? samples.fill(0) : samples); return; }
          const told = JSON.parse(data);
          if (told.error) problem = told.error;
          if (told.listens) {
            listens = true;
            resolve({ rate: RATE, mute: on => { silent = on; }, close() { closed = true; mine.close(); } });
            give();
          }
          if (told.cleared) {
            cleared = told.cleared;
            if (clearing.has(cleared)) { clearing.get(cleared)(told.played); clearing.delete(cleared); }
          } else if (told.played !== undefined && cleared === clears) { played = told.played; settle(); }
        };
        mine.onclose = () => {
          if (mine !== socket) return;
          const listened = listens;
          listens = false; cleared = clears; made = sent = played = dry = 0; items = []; waiting = [];
          settle();
          if (closed) return;
          if (listened) { if (ended) ended(problem); }
          else reject(Object.assign(new Error(problem || tr('voice.microphoneFailed', 'The microphone could not be used: {error}', { error: tr('call.lost', 'The connection was lost.') })), { final: !!problem }));
        };
      }),
      wake() {},
      close() { if (socket) socket.close(); },
    };
  }

  const now = () => performance.now() / 1000;
  const pause = seconds => new Promise(resolve => setTimeout(resolve, 1000 * seconds));
  const RETRIES = [0.1, 0.5, 1, 2, 4]; // the pauses before each new try to have back what was lost
  const newId = () => Math.random().toString(36).slice(2, 14);
  const fill = (text, values) => text.replace(/\{(\w+)\}/g, (all, name) => name in values ? String(values[name]) : all);
  const HANDSET = '<path d="M3 14.5v-2C5.5 9.8 8.6 8.5 12 8.5s6.5 1.3 9 4v2c0 .8-.7 1.4-1.5 1.2l-3-.7c-.6-.1-1-.6-1-1.2V12a11 11 0 0 0-7 0v1.8c0 .6-.4 1.1-1 1.2l-3 .7c-.8.2-1.5-.4-1.5-1.2Z"/>';
  const ICONS = {
    call: '<g transform="rotate(-135 12 12)">' + HANDSET + '</g>',
    microphone: '<path d="M12 15a4 4 0 0 0 4-4V6a4 4 0 0 0-8 0v5a4 4 0 0 0 4 4Zm7-4a7 7 0 0 1-14 0m7 7v4"/>',
    muted: '<path d="M16 11V6a4 4 0 0 0-7.6-1.7M8 8v3a4 4 0 0 0 6 3.5M19 11a7 7 0 0 1-.9 3.4M16 16.8A7 7 0 0 1 5 11m7 7v4M3 3l18 18"/>',
    leave: HANDSET,
  };
  /** Puts an icon into a button, and what it does into words. */
  function icon(node, name, label) {
    node.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICONS[name] + '</svg>';
    node.title = label; node.setAttribute('aria-label', label);
  }

  /** What the user's clock shows. */
  function clock() {
    const at = new Date(), ahead = -at.getTimezoneOffset(), two = minutes => String(Math.floor(Math.abs(minutes))).padStart(2, '0');
    return new Date(at.getTime() + 60000 * ahead).toISOString().slice(0, 19) + (ahead < 0 ? '-' : '+') + two(ahead / 60) + ':' + two(ahead % 60);
  }

  /** The language the page is in: the app's own, or the browser's. */
  const language = () => (window.TensorAgentI18n && window.TensorAgentI18n.lang) || navigator.language || '';

  /** A picture as the live conversation takes it: a data URL. */
  async function picture(address) {
    const response = await fetch(address);
    if (!response.ok) throw new Error(response.statusText || 'HTTP ' + response.status);
    const blob = await response.blob();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(blob);
    });
  }

  /**
   * How far the agent is in a turn, as it would say it itself. The page gives it each frame of the turn (/api/chat): take(frame). A voice that read the agent's
   * thoughts instead took for done what those only meant to do.
   */
  function progress() {
    const thinks = 'thinking about the next step, and nothing is running', steps = [];
    let detail = '', doing = thinks, text = 0;
    const named = (tool, what) => String(tool || 'a tool').replace(/^mcp__/, '').replace(/_+/g, ' ') + (what ? ': ' + (what.length > 100 ? what.slice(0, 100) + ' …' : what) : '');
    return {
      take(f) {
        const phase = f.tool_progress;
        text = f.token ? text + f.token.length : 0;
        if (phase === 'running') {
          const s = Math.round(f.seconds || 0);
          detail = f.detail || detail;
          doing = `running this, for ${s < 100 ? s + ' seconds' : Math.round(s / 60) + ' minutes'} so far, and waiting for it to end: ${named(f.tool, detail)}`;
        } else if (phase === 'writing') doing = 'preparing the next step, which has not begun: ' + named(f.tool);
        else if (phase || f.thinking) doing = thinks;
        // A few words may be a note before the next step.
        else if (f.token) doing = text > 150 ? 'writing my answer: I have all that I need for it' : thinks;
        // (/root is the agent itself: others may work for it.)
        if (f.skill_step && (!f.agent_id || f.agent_id === '/root')) {
          const line = named(f.skill_step, detail || f.detail) + (f.ok === false ? ' (failed)' : ''), last = steps[steps.length - 1];
          if (last && last.line === line) last.times++; else steps.push({ line, times: 1 });
          detail = '';
        }
        if (phase && phase !== 'running') detail = '';
      },
      told() {
        const last = steps.slice(-10).map(({ line, times }) => times > 1 ? `${line} (${times} times)` : line);
        return { done: (steps.length > last.length ? '…; ' : '') + (last.join('; ') || 'nothing yet'), now: doing };
      }
    };
  }

  let calling = null;

  /**
   * A call with the chat's agent, as on the phone. To be begun in a click (browserLine). The voice (a live conversation with
   * the model, /v1/realtime) talks with the user all the time and has the agent work, whose turns are the page's own. `page` is the chat:
   *   mount                 the call's bar is put into it
   *   sound                 the address of an app's own microphone and loudspeaker (ownLine), or none: the browser's
   *   choices()             what /api/voice/call is to know: the chat's skills and MCP servers, and the voice
   *   history()             the chat's messages, [{ role, content, call }]
   *   caption(role)         begins a message of the call; its set(text, whole) is called as the words come, last with none if there were none
   *   working()             the turn that the agent is in, whoever began it, or null: { asked, request, since, session, progress, finished }: the message it
   *                         answers, that in words, when it began (Date.now()), its chat's session, how far it is (progress), and what it comes to: a promise of
   *                         { answer }, with `cut` if the reply reached its limit before its end, { error } or { stopped }
   *   show(request, message)  what the agent is asked for stands in the chat from now on: as a new message, or as `message`, which say() was given. Returns it, or
   *                         null if the chat is gone
   *   ask(message)          has the agent answer such a message, now that it is free
   *   told(turn, message)   ... or it has read it in the turn it was in: the answer of that is one to it too
   *   stop()                stops the agent
   *   doing()               what the agent is doing, as the chat shows it
   *   unheard(messages)     nobody has answered these, which say() was given: they are messages to the agent like any other
   *   note(text)            tells the user something about the call
   *   changed(on, error)    the call has begun, or ended: because of an error, or null
   */
  function call(page) {
    if (calling) return calling;
    const why = whyDeaf(page.sound, tr('call.noMicrophone', 'This app gives its pages no microphone. Open this page in a browser to call.'));
    const line = why ? null : page.sound ? ownLine(page.sound, () => paint()) : browserLine(() => paint());
    const began = now(), session = navigator.audioSession, kept = [];
    let over = false, socket = null, open = false, opened = 0, tries = 0, microphone = null, listening = 0, deaf = 0, player = null, muted = false, awake = null;
    let how = null, texts = null, writes = false; // what /api/voice/call says
    let hearing = false, active = null, awaiting = 0, again = false, failures = 0, sounded = now(), loudness = 0;
    let agent = null, patience = 0, prompted = false, reply = null; // (the last two: the user has said something that no reply is to yet; the reply to it)
    let own = new Set(); // what the voice itself has asked the agent for, on this connection
    let typed = []; // what was typed and has no answer yet
    const news = []; // what the agent has come to, for the voice to tell

    // ---- the bar

    const bar = el('section', 'ts-call'), orb = el('span', 'ts-call-orb'), text = el('div', 'ts-call-text'), time = el('time', 'ts-call-time');
    const state = el('div', 'ts-call-state'), work = el('div', 'ts-call-work');
    const mute = button('', () => { muted = !muted; if (microphone) microphone.mute(muted); paint(); }, 'ts-call-button');
    const leave = button('', () => hangUp(), 'ts-call-button ts-call-leave');
    bar.setAttribute('aria-label', tr('call.title', 'Voice call')); state.setAttribute('role', 'status'); orb.setAttribute('aria-hidden', 'true');
    icon(leave, 'leave', tr('call.leave', 'Hang up'));
    text.append(state, work); bar.append(orb, text, time, mute, leave); page.mount.append(bar);

    function paint() {
      if (over) return;
      const is = !open || !microphone ? tries || deaf ? 'reconnecting' : 'connecting' : hearing ? 'hearing' : player.busy ? 'speaking' : active || awaiting ? 'thinking' : muted ? 'muted' : 'listening';
      const said = {
        connecting: () => tr('call.connecting', 'Connecting…'), reconnecting: () => tr('call.reconnecting', 'The connection was lost. Trying again…'),
        listening: () => tr('call.listening', 'Speak whenever you like'), hearing: () => tr('call.hearing', 'Listening…'), muted: () => tr('call.muted', 'Your microphone is off'),
        thinking: () => tr('call.thinking', 'Thinking…'), speaking: () => tr('call.speaking', 'Speaking. You can interrupt'),
        failed: () => tr('call.failed', 'The voice could not answer. Please say it again.'),
      }[failures && (is === 'listening' || is === 'muted') ? 'failed' : is]();
      if (bar.dataset.state !== is) bar.dataset.state = is;
      if (state.textContent !== said) state.textContent = said;
      const doing = agent ? tr('call.working', 'Agent: {doing}', { doing: page.doing() || agent.turn.request }) : '';
      if (work.textContent !== doing) work.textContent = doing;
      work.hidden = !doing;
      if (mute.getAttribute('aria-pressed') !== String(muted)) {
        mute.setAttribute('aria-pressed', String(muted));
        icon(mute, muted ? 'muted' : 'microphone', muted ? tr('call.unmute', 'Turn the microphone on') : tr('call.mute', 'Turn the microphone off'));
      }
      orb.style.setProperty('--level', Math.min(1, 6 * (player && player.busy ? player.level : muted ? 0 : loudness)).toFixed(2));
      const seconds = Math.floor(now() - began), clock = Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
      if (time.textContent !== clock) time.textContent = clock;
    }

    // ---- what is said, in the chat

    const captions = new Map(); // the caption that an item's words are in, by the item's id
    const order = []; // the captions, and what else came between them

    function caption(id, role) {
      if (captions.has(id)) return;
      const last = order[order.length - 1];
      // What the user says before anyone has answered is one message.
      const it = role === 'user' && last && last.role === role ? last : { role, view: page.caption(role), parts: new Map() };
      if (it !== last) order.push(it);
      it.parts.set(id, { words: '', whole: false }); captions.set(id, it);
    }

    /** An item's words so far, or all of them. */
    function write(id, words, whole) {
      const it = captions.get(id);
      if (!it) return;
      const part = it.parts.get(id);
      part.words = words(part.words); part.whole = part.whole || !!whole;
      const parts = Array.from(it.parts.values()), all = parts.map(p => p.words).filter(Boolean)
        .reduce((before, more) => before + (!before || /[　-ヿ㐀-鿿＀-￯]$/.test(before) ? '' : ' ') + more, '');
      it.words = all; it.whole = parts.every(p => p.whole);
      it.view.set(all, it.whole);
      if (it.whole && !all && order.includes(it)) order.splice(order.indexOf(it), 1);
    }

    /** Nobody writes down any more of what was said so far. */
    function unwritten() {
      for (const [id, it] of captions) if (!it.whole) write(id, words => words || (it.role === 'user' ? tr('call.spoken', '(spoken)') : ''), true);
    }

    // ---- the live conversation

    const send = message => { if (socket && socket.readyState === 1) socket.send(JSON.stringify(message)); };
    const add = item => send({ type: 'conversation.item.create', item });
    const respond = () => { send({ type: 'response.create' }); awaiting = now(); };

    /** The voice stops speaking. The model is told how much of it the user heard, and says which words those were. */
    async function hush() {
      for (const { id, seconds } of await player.clear()) {
        send({ type: 'conversation.item.truncate', item_id: id, content_index: 0, audio_end_ms: Math.max(0, Math.floor(1000 * (seconds - line.late))) });
        send({ type: 'conversation.item.retrieve', item_id: id });
      }
    }

    const on = {
      'session.created'() {
        send({ type: 'session.update', session: how.session });
        how.items.forEach(add);
        own = new Set();
        if (follow()) knows(agent.turn);
        open = true; opened = now();
        for (const audio of kept.splice(0)) send({ type: 'input_audio_buffer.append', audio });
        read();
      },
      'input_audio_buffer.speech_started'() { hearing = true; awaiting = 0; hush(); },
      'input_audio_buffer.speech_stopped'() { hearing = false; prompted = true; awaiting = now(); },
      'conversation.item.added'({ item }) {
        if (item.role !== 'user' || !item.content.some(part => part.type === 'input_audio')) return;
        caption(item.id, 'user');
        write(item.id, words => writes ? words : tr('call.spoken', '(spoken)'), !writes);
      },
      // (The first of them come while the user still speaks.)
      'conversation.item.input_audio_transcription.delta'({ item_id, delta }) { caption(item_id, 'user'); write(item_id, words => words + delta); },
      'conversation.item.input_audio_transcription.completed': ({ item_id, transcript }) => write(item_id, () => transcript.trim(), true),
      'conversation.item.input_audio_transcription.failed': ({ item_id }) => write(item_id, words => words || tr('call.spoken', '(spoken)'), true),
      'response.created'({ response }) { active = response.id; awaiting = 0; if (prompted) { prompted = false; reply = active; } },
      'response.output_item.added'({ item }) {
        typed = typed.filter(it => !it.told);
        if (item.type === 'message') { caption(item.id, 'assistant'); player.begin(item.id); }
      },
      'response.output_audio_transcript.delta': ({ item_id, delta }) => write(item_id, words => words + delta),
      'response.output_audio_transcript.done': ({ item_id, transcript }) => write(item_id, () => transcript.trim(), true),
      'response.output_audio.delta': ({ item_id, delta }) => player.play(item_id, fromWire(delta)),
      'response.output_audio.done': ({ item_id }) => player.end(item_id),
      'response.function_call_arguments.done': called => { run(called); },
      'response.done'({ response }) {
        if (active === response.id) active = null;
        if (response.status === 'failed') {
          const problem = (response.status_details && response.status_details.error) || {};
          console.warn('The voice could not answer:', problem.message);
          if (++failures === 3) { hangUp(problem.message || tr('call.lost', 'The connection was lost.')); return; }
        } else if (response.status !== 'cancelled') failures = 0;
        if (again) { again = false; prompted = true; respond(); }
      },
      'conversation.item.retrieved'({ item }) {
        const spoken = item.content.find(part => part.type === 'output_audio');
        if (spoken) write(item.id, () => (spoken.transcript || '').trim(), true);
      },
      error({ error }) {
        console.warn('The live conversation refused something:', error.message);
        // (A reply has just begun, and does not know of what this one was to answer.)
        if (error.code === 'conversation_already_has_active_response') { awaiting = 0; again = true; }
      },
    };

    async function connect() {
      // (Not what it is still to answer: it reads that as messages.)
      const messages = page.history().filter(message => !typed.some(it => it.message === message)).slice(-40).map(({ role, content, call }) => ({ role, content, call }));
      const response = await fetch('/api/voice/call', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.assign({ now: clock(), language: language(), messages }, page.choices())) });
      const answer = await response.json().catch(() => ({}));
      if (!response.ok) throw Object.assign(new Error(answer.error || response.statusText), { final: response.status < 500 });
      if (over) return;
      how = answer; texts = how.agent; writes = !!(how.session.audio.input && how.session.audio.input.transcription);
      const address = new URL(how.url, location.href);
      address.protocol = address.protocol.replace('http', 'ws');
      const mine = socket = new WebSocket(address, ['realtime']);
      mine.onmessage = ({ data }) => {
        if (mine !== socket || over) return;
        const event = JSON.parse(data);
        if (on[event.type]) { on[event.type](event); paint(); }
      };
      mine.onclose = () => { if (mine === socket) lost(); };
    }

    /** The connection is gone, or was not to be had. The chat has what was said: the next one goes on from there. */
    async function lost(problem) {
      if (over) return;
      if (open && now() - opened > 5) tries = 0;
      socket = null; open = hearing = again = false; active = null; awaiting = 0;
      unwritten();
      typed.forEach(it => { it.told = false; });
      player.clear();
      if (problem && problem.final || tries === RETRIES.length) { hangUp(problem && problem.message || tr('call.lost', 'The connection was lost.')); return; }
      await pause(RETRIES[tries++]);
      if (!over) connect().catch(lost);
    }

    async function openMicrophone() {
      const opened = await line.listen(samples => {
        if (over) return;
        loudness = loudnessOf(samples);
        const audio = toWire(samples);
        if (open) send({ type: 'input_audio_buffer.append', audio });
        else if (kept.push(audio) > 500) kept.shift(); // (10 s of what is said meanwhile)
      }, error => deafened(error && Object.assign(new Error(error), { final: true })));
      if (over) { opened.close(); return; }
      microphone = opened; listening = now();
      microphone.mute(muted);
      paint();
    }

    /** The microphone is gone, or was not to be had again: a headset was taken away, a real call came in, or the device slept. */
    async function deafened(problem) {
      if (over) return;
      if (microphone && now() - listening > 5) deaf = 0;
      microphone = null;
      if (problem && problem.final || deaf === RETRIES.length) { hangUp(problem && problem.message || tr('call.lost', 'The connection was lost.')); return; }
      await pause(RETRIES[deaf++]);
      if (!over) openMicrophone().catch(deafened);
    }

    // ---- the agent

    const doing = () => fill(texts.working, agent.turn.progress.told());

    /** A function's call and its result, as if the voice had made it: that is how it learns what happens outside of the call. */
    function called(name, given, output) {
      const call_id = 'call_' + newId();
      add({ type: 'function_call', call_id, name, arguments: JSON.stringify(given) });
      add({ type: 'function_call_output', call_id, output });
    }

    /** An answer as the voice is to tell it, which does not say what stands in brackets: that comes between commas. Without its code and the addresses of its links. */
    function told(answer) {
      return answer.replace(/```[\s\S]*?(?:```|$)|!?\[([^\]\n]*)\]\([^)\n]*\)|([ \t]+\(|（)([^()（）\n]+)[)）]([ \t]*[\p{L}\p{N}])?/gu, (all, link, open, aside, next) => {
        if (!open) return link === undefined ? '(code)' : link;
        const comma = open === '（' ? '，' : ', ';
        return comma + aside + (next ? comma + next.trim() : '');
      }).trim();
    }

    /** Have the voice tell something: it comes to it as what check_agent says. */
    function tell(output) { called('check_agent', {}, output); respond(); }

    /** The voice knows what the agent is at work on, though it has not asked for it here. */
    function knows(turn) { called('ask_agent', { request: turn.request.slice(0, 1500) }, texts.started); }

    /** The turn that the agent is in, whoever began it, now or before the call: the user hears what comes of it. */
    function follow() {
      const turn = texts && page.working();
      if (turn && (!agent || agent.turn !== turn)) {
        const mine = agent = { turn, began: now() - (Date.now() - turn.since) / 1000 };
        patience = 20;
        mine.done = turn.finished.then(end => {
          if (agent === mine) agent = null;
          if (!over && !mine.stopped && !end.stopped) {
            const said = told(end.answer || ''), answer = said.length > 3000 ? said.slice(0, 3000) + ' …' : said || '(nothing)';
            news.push(end.error ? fill(texts.failed, { answer: end.error }) : fill(end.cut ? texts.cut : texts.finished, { answer, done: turn.progress.told().done }));
          }
          return end;
        });
        if (open && !own.has(turn.asked)) knows(turn);
      }
      return agent;
    }

    async function run({ response_id, call_id, name, arguments: given }) {
      let request = '';
      try { request = String(JSON.parse(given).request || '').trim(); } catch (e) { /* It is told that it is missing. */ }
      // It speaks about what it has asked for in its reply to the user, and once: left to itself it asks again and again how far the agent is.
      const answer = (output, speaks) => { add({ type: 'function_call_output', call_id, output }); if (speaks && reply && response_id === reply) { reply = null; respond(); } };
      follow();
      if (name === 'stop_agent' && agent) { agent.stopped = true; page.stop(); answer(texts.stopped, true); return; }
      if (name !== 'ask_agent') { answer(agent ? doing() : texts.idle, true); return; }
      if (!request) { answer('Error: the request is missing.', true); return; }
      answer(agent ? texts.added : texts.started);
      // The agent reads what was said on the call, and the user's last words are still being written down.
      for (const end = now() + 1.5; now() < end && order.some(it => it.role === 'user' && !it.whole); ) await pause(0.05);
      ask(request);
    }

    /** Has the agent work on something, or tells the one at work. It is asked for in the chat at once, and not forgotten when the call ends meanwhile. */
    async function ask(request, message) {
      const words = order.slice(order.findLastIndex(it => it.role === 'agent') + 1).filter(it => it.role === 'user').map(it => it.words).filter(Boolean).join(' ');
      order.push({ role: 'agent' });
      const shown = page.show(request, message);
      if (!shown) return;
      if (!message) own.add(shown);
      while (follow()) {
        const at = agent, read = !message && await tells(at, words ? fill(texts.addition, { request, words }) : request, shown);
        if (read) { at.turn.request += '\n' + request; page.told(at.turn, shown); }
        // (Where nobody can say whether it was read, it is better not done twice: it is in the chat. And who stops the agent means all of it.)
        if (read !== false || (await at.done).stopped) return;
      }
      page.ask(shown);
      follow();
    }

    /** Says more to the agent at work. Whether it has read it: false if its turn ended before, and null if the host does not say. */
    async function tells({ turn, done }, text, message) {
      // By the id the host knows what it has been told already: it is asked again after a while, and when the connection was lost.
      // (The message is as the chat has it, for a host that keeps the chat itself.)
      const body = JSON.stringify({ sessionId: turn.session, id: newId(), text, message });
      let ended = false, failed = 0;
      done.then(() => { ended = true; failed = 0; });
      for (;;) {
        const response = await fetch('/api/chat/add', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }).catch(() => null);
        const told = response && response.ok && await response.json().catch(() => null);
        if (told && told.read != null) return told.read;
        if (response && !response.ok && response.status < 500) return false;
        if (told) { failed = 0; continue; }
        if (ended && failed === RETRIES.length) return null;
        await pause(RETRIES[Math.min(failed++, RETRIES.length - 1)]);
      }
    }

    const timer = setInterval(() => {
      const at = now();
      follow();
      if (awaiting && at - awaiting > 8) awaiting = 0;
      if (!open || hearing || awaiting || active || player.busy) sounded = at;
      else if (at - sounded > 0.4 && news.length) tell(news.shift());
      else if (agent && at - Math.max(sounded, agent.began) > patience) { patience = Math.min(160, 2 * patience); tell(doing()); }
      paint();
    }, 200);

    // ---- the call

    function hangUp(error) {
      if (over) return;
      over = true; open = false; calling = null;
      clearInterval(timer);
      document.removeEventListener('visibilitychange', wake);
      if (socket) socket.close();
      if (microphone) microphone.close();
      if (line) line.close();
      if (awake) awake.release().catch(() => {});
      if (session) session.type = 'auto';
      unwritten();
      bar.remove();
      page.changed(false, typeof error === 'string' ? error : null);
      if (typed.length) page.unheard(typed.splice(0).map(it => it.message));
    }

    /** The screen stays on, and sound that the system has stopped comes back. */
    async function wake() {
      if (over || document.visibilityState !== 'visible') return;
      line.wake();
      if (navigator.wakeLock) awake = await navigator.wakeLock.request('screen').catch(() => null);
      if (over && awake) awake.release().catch(() => {});
    }

    /**
     * What the user types meanwhile, which stands in the chat as `message`: the voice reads it, and sees the pictures at these addresses. What it cannot
     * take, such as other files (`files`), is for the agent.
     */
    async function say(words, message, pictures, files) {
      const it = { words, message, pictures, files, ready: false, told: false, seen: [], problem: null };
      typed.push(it); order.push({ role: 'typed' });
      try { it.seen = await Promise.all((files || how && !how.sees ? [] : pictures).map(picture)); } catch (e) { it.problem = e; }
      it.ready = true;
      read();
    }

    /** All that was typed is read once there is somebody to read it, and has one answer. */
    function read() {
      if (!open || typed.some(it => !it.ready)) return;
      const fresh = typed.filter(it => !it.told), forAgent = fresh.filter(it => it.files || it.pictures.length && !how.sees);
      typed = typed.filter(it => !forAgent.includes(it));
      if (texts) for (const it of forAgent) ask(it.words, it.message);
      else if (forAgent.length) page.unheard(forAgent.map(it => it.message));
      const forVoice = fresh.filter(it => !forAgent.includes(it));
      if (!forVoice.length) return;
      if (active) send({ type: 'response.cancel' });
      hush();
      for (const it of forVoice) {
        it.told = true;
        if (it.problem) page.note(tr('call.pictureFailed', 'The picture could not be shown on the call: {error}', { error: it.problem.message || it.problem }));
        const content = it.seen.map(url => ({ type: 'input_image', image_url: url })).concat(it.words ? [{ type: 'input_text', text: it.words }] : []);
        if (content.length) add({ type: 'message', role: 'user', content });
      }
      prompted = true;
      respond();
    }

    calling = { say, hangUp: () => hangUp() };
    page.changed(true, null);
    paint();
    (async () => {
      if (!line) throw new Error(why);
      if (session && !page.sound) session.type = 'play-and-record';
      document.addEventListener('visibilitychange', wake); wake();
      player = await line.speaker();
      connect().catch(lost);
      await openMicrophone();
    })().catch(e => hangUp(e.message || String(e)));
    return calling;
  }

  window.TensorSharpVoice = Object.freeze({ voices, call, progress, icon });
})();
