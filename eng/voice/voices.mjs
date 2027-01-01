// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Makes a voice in the page's dialog, from the microphone and from a file, picks it, and forgets it. See README.md.
//   node eng/voice/voices.mjs --url http://127.0.0.1:5000 --clip SPEECH.wav --output artifacts/voice [--keep] [--browser webkit]
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { openPage, options } from './browser.mjs';

const { url = 'http://127.0.0.1:5000', clip, output = 'artifacts/voice', browser = 'chrome', chrome, keep, width = 1280, height = 900, cookie } = options(process.argv.slice(2));
if (!clip) throw new Error('--clip: a recording of 4 to 12 seconds of speech');
mkdirSync(output, { recursive: true });
const page = await openPage(url, { browser, chrome, width: +width, height: +height, cookies: cookie ? [JSON.parse(cookie)] : [] });
const shot = name => page.screenshot(path.join(output, `voices-${name}.png`));
const done = (name, detail = '') => console.log('PASS', name, detail);
const field = (selector, value) => page.run((s, v) => { const n = document.querySelector(s); if (typeof v === 'boolean') { if (n.checked !== v) n.click(); } else { n.value = v; n.dispatchEvent(new Event('input')); } }, selector, value);
const buttons = () => page.run(() => Object.fromEntries([...document.querySelectorAll('.ts-voice button')].map(b => [b.textContent, !b.disabled])));
const press = label => page.run(l => { const b = [...document.querySelectorAll('.ts-voice button')].find(n => n.textContent.includes(l)); if (!b) throw new Error('No button ' + l); b.click(); }, label);
const status = () => page.run(() => document.querySelector('.ts-voice-status').textContent);
const picker = () => page.run(() => ({ voices: [...document.querySelectorAll('#speech-voice option')].map(o => o.value), picked: document.getElementById('speech-voice').value }));
try {
  await page.until(() => document.getElementById('speech-toggle').offsetParent !== null || getComputedStyle(document.getElementById('speech-toggle').closest('label')).display !== 'none', 30, 'the switch for spoken replies');
  assert.equal(await page.run(() => document.getElementById('speech-toggle').checked), false);
  await page.until(() => getComputedStyle(document.getElementById('speech-voices')).display !== 'none', 5, 'the button of the voices, without spoken replies');
  const before = (await picker()).voices;
  await page.click('#speech-voices');
  await page.until(() => document.querySelector('.ts-voice-panel'), 5);
  { const can = await buttons(); assert.deepEqual([can['● Record'], can['Choose a recording…'], can['Make the voice']], [true, true, false]); }
  done('dialog'); await shot('dialog');

  // From the microphone.
  await press('Record');
  await page.until(() => [...document.querySelectorAll('.ts-voice button')].some(b => b.textContent.startsWith('■')), 10, 'recording');
  const asked = await page.run(() => window.__microphone.asked.at(-1).audio);
  assert.deepEqual([asked.echoCancellation, asked.noiseSuppression, asked.autoGainControl], [false, true, false]);
  const seconds = await page.say(clip);
  await new Promise(resolve => setTimeout(resolve, 1000 * Math.min(seconds, 11) + 300)); await shot('recording');
  if (Object.keys(await buttons()).some(b => b.startsWith('■'))) await press('■');
  await page.until(() => { const a = document.querySelector('.ts-voice audio'); return !a.hidden && a.duration > 3 && a.duration; }, 5, 'the recording to hear');
  assert.equal((await buttons())['Make the voice'], false);
  await field('.ts-voice-field input', 'Page voice');
  assert.equal((await buttons())['Make the voice'], false);
  await field('.ts-voice-check input', true);
  assert.equal((await buttons())['Make the voice'], true);
  await shot('ready');
  let began = Date.now(); await press('Make the voice');
  await page.until(() => document.querySelector('.ts-voice-status').textContent.includes('ready'), 30, 'the voice');
  done('recorded', `${Date.now() - began} ms`); await shot('made');
  assert.deepEqual(await picker(), { voices: [...before, 'Page voice'], picked: 'Page voice' });

  // The same name again is refused, in words.
  const from = async name => {
    await page.run((base64, file) => {
      const list = new DataTransfer(); list.items.add(new File([Uint8Array.from(atob(base64), c => c.charCodeAt(0))], file, { type: 'audio/wav' }));
      const input = document.querySelector('.ts-voice input[type=file]'); input.files = list.files; input.dispatchEvent(new Event('change'));
    }, readFileSync(clip).toString('base64'), path.basename(clip));
    await field('.ts-voice-field input', name); await field('.ts-voice-check input', true); await press('Make the voice');
  };
  await from('page voice');
  await page.until(() => document.querySelector('.ts-voice-status').dataset.error === 'true', 30, 'the refusal');
  done('refused', await status());
  await from('From a file');
  await page.until(() => document.querySelector('.ts-voice-status').textContent.includes('ready'), 30, 'the voice of the file');
  assert.equal((await picker()).picked, 'From a file');
  done('from a file');
  if (!keep) {
    for (const name of ['Page voice', 'From a file']) {
      const remove = `.ts-voice-delete[aria-label*="${name}"]`;
      await page.click(remove); assert.match(await page.run(s => document.querySelector(s).textContent, remove), /good/);
      await page.click(remove); await page.until(`!document.querySelector('${remove}')`, 10, 'deleted');
    }
    assert.deepEqual((await picker()).voices, before); done('deleted');
  }
  await page.run(() => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })));
  assert.equal(await page.run(() => !!document.querySelector('.ts-voice')), false); done('closed');
  assert.deepEqual(page.log.filter(line => line.startsWith('exception') || line.startsWith('error')), []);
} catch (e) { await shot('failed').catch(() => {}); console.error(page.log.slice(-20).join('\n')); throw e; } finally { await page.close(); }
