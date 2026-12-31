// Copyright (c) Zhongkai Fu. Licensed under the BSD-3-Clause license.
// Speech in the pages of TensorSharp.Server.Host and TensorAgent: the microphone, and the voices a user makes from recordings.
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

  /** Why this page cannot listen, or null. A browser gives a page the microphone only at localhost or over HTTPS, an app's web view maybe not even there. */
  function whyDeaf() {
    return navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.AudioWorkletNode ? null
      : window.isSecureContext ? tr('voice.noRecording', 'This app cannot record here. Choose a recording instead.')
        : tr('voice.noMicrophone', 'The browser lets a page use the microphone only at localhost or over HTTPS.');
  }

  /** A recording begins, or has ended. Nothing may sound into it: the page speaks no reply meanwhile, and leaves the audio to the microphone. */
  function recording(on) {
    if (on) document.querySelectorAll('audio, video').forEach(player => player.pause());
    document.dispatchEvent(new CustomEvent('ts-recording', { detail: on }));
  }

  /**
   * Listens until close(): heard(samples) is called with each 20 ms, mono at `rate`.
   * `sound` says what the browser may do to it (echoCancellation, noiseSuppression, autoGainControl).
   */
  async function listen(heard, sound) {
    const deaf = whyDeaf();
    if (deaf) throw new Error(deaf);
    const stream = await navigator.mediaDevices.getUserMedia({ audio: Object.assign({ channelCount: 1 }, sound) }).catch(e => {
      throw new Error(e && e.name === 'NotAllowedError' ? tr('voice.microphoneRefused', 'The microphone is not allowed. Allow it for this page and try again.')
        : e && e.name === 'NotFoundError' ? tr('voice.microphoneMissing', 'No microphone was found.')
          : tr('voice.microphoneFailed', 'The microphone could not be used: {error}', { error: (e && e.message) || e }));
    });
    let context = null;
    const close = () => {
      stream.getTracks().forEach(track => track.stop());
      if (context && context.state !== 'closed') context.close().catch(() => {});
    };
    try {
      context = new (window.AudioContext || window.webkitAudioContext)();
      const code = URL.createObjectURL(new Blob([CAPTURE], { type: 'text/javascript' }));
      try { await context.audioWorklet.addModule(code); } finally { URL.revokeObjectURL(code); }
      const node = new AudioWorkletNode(context, 'ts-capture', { numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit' });
      node.port.onmessage = message => heard(message.data);
      context.createMediaStreamSource(stream).connect(node);
      // (A node that leads nowhere is not run by every browser; this one is silent.)
      node.connect(context.destination);
      // (While a phone call or Siri has the audio it does not resume: the microphone is not to stay on for that.)
      if (context.state !== 'running') await Promise.race([context.resume(), new Promise((_, reject) => setTimeout(() =>
        reject(new Error(tr('voice.microphoneFailed', 'The microphone could not be used: {error}', { error: context.state }))), 5000))]);
      return { rate: context.sampleRate, close };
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
   * changed(speechOutput, made) is called with what the host says after each change, and the name of a voice that was made.
   */
  function voices(cloning, changed) {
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
        const listening = await listen(heard => {
          if (!microphone) return;
          pieces.push(heard);
          if (seconds() >= cloning.mostSeconds) stop();
          paint();
        }, { echoCancellation: false, noiseSuppression: true, autoGainControl: false });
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
      el('p', 'ts-voice-hint', tr('voice.how', 'Replies can be spoken with a voice from a recording: {least} to {most} seconds of one person speaking clearly, in a quiet room.',
        { least: cloning.leastSeconds, most: cloning.mostSeconds })),
      el('p', 'ts-voice-hint', tr('voice.example', 'You could read this: “After lunch the sun came out, so we walked along the river, bought two coffees and talked about where to go next summer.”')),
      sources, named, agreed, status, actions);
    cover.append(panel); document.body.append(cover);
    fill(); paint();
    open = { close };
    (whyDeaf() ? choose : record).focus();
    if (whyDeaf()) { record.hidden = true; say(whyDeaf()); }
    return open;
  }

  window.TensorSharpVoice = Object.freeze({ voices });
})();
