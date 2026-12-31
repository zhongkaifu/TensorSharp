// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A headless Chrome whose microphone says what a script wants it to, for the checks of the pages' voice features
// (over the DevTools protocol with Node's own WebSocket; no packages). See README.md.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export function chromePath(given) {
  const cache = [path.join(os.homedir(), 'Library/Caches/ms-playwright'), path.join(os.homedir(), '.cache/ms-playwright')].filter(existsSync);
  // (Playwright's before the installed one: a test has no business in the browser its user works with.)
  const found = [given, process.env.CHROME,
    ...cache.flatMap(folder => readdirSync(folder).filter(d => d.startsWith('chromium-')).sort().reverse().flatMap(d => [
      path.join(folder, d, 'chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'), path.join(folder, d, 'chrome-linux64/chrome'), path.join(folder, d, 'chrome-linux/chrome')])),
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium']
    .find(candidate => candidate && existsSync(candidate));
  if (!found) throw new Error('No Chrome found: pass --chrome or set CHROME.');
  return found;
}

// The page's microphone is a stream that plays the clips the script hands it, and silence between them. Everything after it is the page's own.
const MICROPHONE = `(() => {
  let context, out;
  const open = () => { if (!context) { context = new AudioContext(); out = context.createMediaStreamDestination(); const quiet = context.createConstantSource(); quiet.offset.value = 0; quiet.connect(out); quiet.start(); } return context.resume(); };
  const media = navigator.mediaDevices;
  window.__microphone = { asked: [], async say(base64) {
      await open();
      const clip = await context.decodeAudioData(Uint8Array.from(atob(base64), c => c.charCodeAt(0)).buffer);
      const source = context.createBufferSource(); source.buffer = clip; source.connect(out); source.start();
      return clip.duration;
    } };
  if (media) media.getUserMedia = async constraints => { window.__microphone.asked.push(constraints); await open(); return out.stream.clone(); };
})();`;

/** Opens `url`; the answer's functions act on the page. */
export async function openPage(url, { chrome, width = 1280, height = 900, scale = 2, microphone = true, flags = [], cookies = [] } = {}) {
  const profile = mkdtempSync(path.join(os.tmpdir(), 'ts-voice-'));
  const browser = spawn(chromePath(chrome), ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', '--no-default-browser-check',
    `--window-size=${width},${height}`, '--autoplay-policy=no-user-gesture-required', '--use-fake-ui-for-media-stream', ...(process.getuid && process.getuid() === 0 ? ['--no-sandbox'] : []), ...flags, 'about:blank'],
  { stdio: ['ignore', 'ignore', 'pipe'] });
  const endpoint = await new Promise((resolve, reject) => {
    let said = '';
    browser.stderr.on('data', data => { said += data; const at = said.match(/ws:\/\/[^\s]+/); if (at) resolve(at[0]); });
    browser.on('exit', code => reject(new Error(`Chrome ended (${code}): ${said.slice(-400)}`)));
  });
  const port = new URL(endpoint).port;
  const target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page');
  const socket = new WebSocket(target.webSocketDebuggerUrl); await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  let id = 0; const waiting = new Map(), log = [];
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) { const { resolve, reject, method } = waiting.get(message.id); waiting.delete(message.id); message.error ? reject(new Error(method + ': ' + message.error.message)) : resolve(message.result); return; }
    if (message.method === 'Runtime.exceptionThrown') log.push('exception: ' + (message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text));
    if (message.method === 'Runtime.consoleAPICalled') log.push(message.params.type + ': ' + message.params.args.map(a => a.value ?? a.description).join(' '));
  };
  const call = (method, params = {}) => new Promise((resolve, reject) => { waiting.set(++id, { resolve, reject, method }); socket.send(JSON.stringify({ id, method, params })); });
  const run = async (code, ...given) => {
    const expression = typeof code === 'function' ? `(${code})(...${JSON.stringify(given)})` : code;
    const { result, exceptionDetails: wrong } = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true });
    if (wrong) throw new Error('In the page: ' + (wrong.exception?.description || wrong.text));
    return result.value;
  };
  const until = async (code, seconds = 30, what = String(code)) => {
    for (const end = Date.now() + 1000 * seconds; ;) {
      const value = await run(code); if (value) return value;
      if (Date.now() > end) throw new Error(`Not within ${seconds} s: ${what.slice(0, 200)}\n${log.slice(-10).join('\n')}`);
      await new Promise(resolve => setTimeout(resolve, 50));
    }
  };
  await call('Page.enable'); await call('Runtime.enable'); await call('Network.enable');
  for (const cookie of cookies) await call('Network.setCookie', cookie);
  await call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: scale, mobile: width < 600 });
  if (microphone) await call('Page.addScriptToEvaluateOnNewDocument', { source: MICROPHONE });
  await call('Page.navigate', { url });
  await until('document.readyState === "complete"', 60, 'the page');
  return {
    run, until, log, call,
    click: selector => run(s => { const n = document.querySelector(s); if (!n) throw new Error('No ' + s); n.click(); }, selector),
    /** Says a WAV file into the page's microphone; resolves with its length in seconds when it has begun. */
    say: file => run(base64 => window.__microphone.say(base64), readFileSync(file).toString('base64')),
    async screenshot(file) { writeFileSync(file, Buffer.from((await call('Page.captureScreenshot', { format: 'png' })).data, 'base64')); return file; },
    async close() { socket.close(); browser.kill(); await new Promise(resolve => browser.once('exit', resolve)); rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); },
  };
}

/** The command line's `--name value` pairs. */
export function options(argv) {
  const given = {};
  for (let i = 0; i < argv.length; i++) if (argv[i].startsWith('--')) given[argv[i].slice(2)] = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : true;
  return given;
}
