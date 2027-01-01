// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A silent browser whose microphone says what a script wants it to, for the checks of the pages' voice features: a headless Chrome
// (over the DevTools protocol with Node's own WebSocket; no packages), macOS's own web view (webkit.swift) or TensorAgent's window. See README.md.
import { execFileSync, spawn } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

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

/** Opens `url` in a `browser` ("chrome", "webkit", or "app" for TensorAgent's own page); the answer's functions act on the page. `before` runs in it before
 *  its own scripts (in the app after them, and before anything is done there). */
export async function openPage(url, { browser = 'chrome', microphone = true, before = null, ...more } = {}) {
  const scripts = [...(microphone && browser !== 'app' ? [MICROPHONE] : []), ...(before ? [`(${before})();`] : [])];
  const page = await ({ webkit, app: application }[browser] ?? chrome)(url, scripts, more), { evaluate, log } = page;
  const run = (code, ...given) => evaluate(typeof code === 'function' ? `(${code})(...${JSON.stringify(given)})` : code);
  const until = async (code, seconds = 30, what = String(code)) => {
    for (const end = Date.now() + 1000 * seconds; ;) {
      const value = await run(code); if (value) return value;
      if (Date.now() > end) throw new Error(`Not within ${seconds} s: ${what.slice(0, 200)}\n${log.slice(-10).join('\n')}`);
      await new Promise(resolve => setTimeout(resolve, 50));
    }
  };
  await until(`location.href !== 'about:blank' && document.readyState === 'complete'`, 60, 'the page');
  return {
    run, until, log, screenshot: page.screenshot, close: page.close,
    click: selector => run(s => { const n = document.querySelector(s); if (!n) throw new Error('No ' + s); n.click(); }, selector),
    /** Says a WAV file into the page's microphone; resolves with its length in seconds when it has begun. */
    say: page.say ?? (file => run(base64 => window.__microphone.say(base64), readFileSync(file).toString('base64'))),
  };
}

/** The web view of macOS. */
async function webkit(url, scripts, { width = 1280, height = 900 }) {
  const source = fileURLToPath(new URL('webkit.swift', import.meta.url)), program = path.join(os.tmpdir(), 'ts-voice-webkit', 'webkit');
  if (!existsSync(program) || statSync(program).mtimeMs < statSync(source).mtimeMs) {
    mkdirSync(path.dirname(program), { recursive: true });
    // (WebKit shows a page navigator.mediaDevices only in a program that says what it wants the microphone for.)
    writeFileSync(path.join(path.dirname(program), 'Info.plist'), '<plist version="1.0"><dict><key>CFBundleIdentifier</key><string>local.tensorsharp.voice-test</string>'
      + '<key>NSMicrophoneUsageDescription</key><string>Never asked for: a page here brings its own.</string></dict></plist>');
    execFileSync('xcrun', ['swiftc', '-O', source, '-o', program], { stdio: ['ignore', 'ignore', 'inherit'] });
  }
  const view = spawn(program, [url, String(width), String(height)], { stdio: ['pipe', 'pipe', 'ignore'] });
  let id = 0; const waiting = new Map(), log = [];
  createInterface({ input: view.stdout }).on('line', line => {
    const message = JSON.parse(line);
    if (message.log !== undefined) { log.push(message.log); return; }
    const { resolve, reject } = waiting.get(message.id); waiting.delete(message.id);
    if (message.error !== undefined) reject(new Error('In the page: ' + message.error)); else resolve(message.value ?? undefined);
  });
  view.on('exit', () => { for (const { reject } of waiting.values()) reject(new Error('The web view ended.')); });
  const ask = more => new Promise((resolve, reject) => { waiting.set(++id, { resolve, reject }); view.stdin.write(JSON.stringify({ id, ...more }) + '\n'); });
  view.stdin.write(JSON.stringify(scripts) + '\n');
  return {
    log,
    // (Through JSON: what the page has as undefined, or a class, cannot be handed over.)
    evaluate: async expression => { const value = await ask({ run: `const value = await (${expression}); return value === undefined ? null : JSON.stringify(value);` }); return value == null ? undefined : JSON.parse(value); },
    screenshot: file => ask({ picture: path.resolve(file) }),
    async close() { view.stdin.end(); await new Promise(resolve => view.exitCode === null ? view.once('exit', resolve) : resolve()); },
  };
}

// What the page plays goes the whole way, and is not heard.
const SILENCE = `(() => {
  const real = Object.getOwnPropertyDescriptor(BaseAudioContext.prototype, 'destination').get, mine = new WeakMap();
  Object.defineProperty(BaseAudioContext.prototype, 'destination', { configurable: true, get() {
    if (!mine.has(this)) { const quiet = this.createGain(); quiet.gain.value = 0; quiet.connect(real.call(this)); mine.set(this, quiet); }
    return mine.get(this);
  } });
})();`;

/** TensorAgent's own window: a build of the app for the Mac with its test hooks (`app`, its .app folder), begun once for all calls with a home folder of its own (`home`) and the
 *  `model` to use, and driven through TENSORAGENT_PAGE_DRIVER. Each page is the app's, loaded anew. What the app writes goes into the file `says`. `aloud`: with the Mac's own
 *  microphone and loudspeaker, which its user has to allow; the clips come on top of what the microphone hears. */
async function application(_, scripts, { app, home, model, says, aloud }) {
  if (!app || !home) throw new Error('--app: the .app folder of a build with test hooks, and --home: a home folder for it');
  const folder = mkdtempSync(path.join(os.tmpdir(), 'ts-voice-app-')), log = [];
  const running = application.running ??= (() => {
    const programs = path.join(path.resolve(app), 'Contents/MacOS'), program = spawn(path.join(programs, readdirSync(programs)[0]), [], {
      env: { ...process.env, HOME: path.resolve(home), CFFIXED_USER_HOME: path.resolve(home), TENSORAGENT_PAGE_DRIVER: folder, ...(aloud ? { TENSORAGENT_PAGE_DRIVER_ALOUD: '1' } : {}),
        ...(model && model !== true ? { TENSORAGENT_USE_MODEL: model } : {}) },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    for (const output of [program.stdout, program.stderr]) createInterface({ input: output }).on('line', line => {
      if (/pagedriver|Unhandled|FAIL/.test(line)) console.error(line);
      if (says) appendFileSync(says, new Date().toISOString().slice(11, 23) + ' ' + line + '\n');
    });
    process.on('exit', () => program.kill());
    program.on('exit', code => { console.error(`The app ended (${code}).`); process.exit(1); });
    return { folder, asked: 0, said: 0 };
  })();
  const evaluate = async expression => {
    const file = path.join(running.folder, String(++running.asked));
    // (WebKit's stacks do not say what went wrong.)
    writeFileSync(file + '.part', `(async () => { try { return await (${expression}); } catch (e) { throw e + '\\n' + (e && e.stack || ''); } })()`); renameSync(file + '.part', file + '.js');
    while (!existsSync(file + '.json')) await new Promise(resolve => setTimeout(resolve, 10));
    const { value, error } = JSON.parse(readFileSync(file + '.json', 'utf8'));
    if (error !== undefined) throw new Error('In the page: ' + error);
    return value ?? undefined;
  };
  if (running.asked) await evaluate(`(window.__old = true, setTimeout(() => location.reload(), 0), 1)`);
  while (!await evaluate(`!window.__old && document.readyState === 'complete'`).catch(() => false)) await new Promise(resolve => setTimeout(resolve, 200));
  for (const script of [SILENCE, ...scripts]) await evaluate(`(() => { ${script} })()`);
  // (The app has a microphone of its own, CallDevice.cs, which hears the driver's folder.)
  const say = async file => {
    const wav = readFileSync(file), form = wav.indexOf('fmt ') + 8, data = wav.indexOf('data', form) + 8, clip = wav.subarray(data, data + wav.readUInt32LE(data - 4));
    if (wav.readUInt32LE(form + 4) !== 24000 || wav.readUInt16LE(form + 2) !== 1 || wav.readUInt16LE(form + 14) !== 16) throw new Error(`${file}: the app hears 24 kHz, mono, PCM16`);
    const said = path.join(running.folder, `say-${++running.said}.pcm`);
    writeFileSync(said + '.part', clip); renameSync(said + '.part', said);
    while (existsSync(said)) await new Promise(resolve => setTimeout(resolve, 5));
    return clip.length / 48000;
  };
  return { evaluate, log, say, screenshot: async () => { throw new Error('No pictures of the app: it is on the screen.'); }, close: async () => {} };
}

async function chrome(url, scripts, { chrome: given, width = 1280, height = 900, scale = 2, flags = [], cookies = [] }) {
  const profile = mkdtempSync(path.join(os.tmpdir(), 'ts-voice-'));
  const browser = spawn(chromePath(given), ['--headless=new', '--mute-audio', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', '--no-default-browser-check',
    `--window-size=${width},${height}`, '--autoplay-policy=no-user-gesture-required', '--use-fake-ui-for-media-stream', ...(process.getuid && process.getuid() === 0 ? ['--no-sandbox'] : []), ...flags, 'about:blank'],
  { stdio: ['ignore', 'ignore', 'pipe'] });
  // It would outlive a test that fails or is stopped.
  const end = () => { browser.kill(); rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); };
  process.on('exit', end); for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.once(signal, () => process.exit(1));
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
  const evaluate = async expression => {
    const { result, exceptionDetails: wrong } = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true });
    if (wrong) throw new Error('In the page: ' + (wrong.exception?.description || wrong.text));
    return result.value;
  };
  await call('Page.enable'); await call('Runtime.enable'); await call('Network.enable');
  for (const cookie of cookies) await call('Network.setCookie', cookie);
  await call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: scale, mobile: width < 600 });
  for (const source of scripts) await call('Page.addScriptToEvaluateOnNewDocument', { source });
  await call('Page.navigate', { url });
  return {
    evaluate, log,
    async screenshot(file) { writeFileSync(file, Buffer.from((await call('Page.captureScreenshot', { format: 'png' })).data, 'base64')); return file; },
    async close() { process.off('exit', end); socket.close(); browser.kill(); await new Promise(resolve => browser.once('exit', resolve)); rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); },
  };
}

/** The command line's `--name value` pairs. */
export function options(argv) {
  const given = {};
  for (let i = 0; i < argv.length; i++) if (argv[i].startsWith('--')) given[argv[i].slice(2)] = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : true;
  return given;
}
