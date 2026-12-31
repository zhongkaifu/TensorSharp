// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Text.Json;

namespace TensorAgent.Tests;

/// <summary>
/// A call itself (<c>TensorSharp.Chat/WebUi/voice.js</c>, the same for TensorSharp.Server.Host's page and this app's), with a stand-in for the chat
/// around it, the live conversation, the microphone and the loudspeaker.
/// </summary>
public sealed partial class WebUiPageTests
{
    /// <summary><c>line</c> is the call's other end: what was sent to it, <c>hear(event)</c> what it says, and <c>chat</c> is the page around the call.</summary>
    private static string Line => """
        var line = { sent: [], sockets: [], said: [], player: null, microphone: null, heard: {} }, clock = Date.now();
        globalThis.performance = { now: function () { return Date.now() - clock; } };
        globalThis.btoa = globalThis.btoa || function (bytes) {
          var made = '', keys = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
          for (var i = 0; i < bytes.length; i += 3) {
            var group = bytes.charCodeAt(i) << 16 | (bytes.charCodeAt(i + 1) || 0) << 8 | (bytes.charCodeAt(i + 2) || 0);
            for (var j = 0; j < 4; j++) made += i + j > bytes.length ? '=' : keys[group >> 18 - 6 * j & 63];
          }
          return made;
        };
        globalThis.Blob = function () {};
        globalThis.URL = function (path, base) { this.protocol = 'http:'; this.toString = function () { return this.protocol + String(base).slice(5).replace(/\/$/, '') + path; }; };
        URL.createObjectURL = function () { return 'blob:'; }; URL.revokeObjectURL = function () {};
        globalThis.WebSocket = function (address, protocols) {
          this.address = String(address); this.protocols = protocols; this.readyState = 0;
          if (this.address.indexOf('/sound') >= 0) { line.device = this; return; }
          line.sockets.push(this); line.socket = this;
        };
        // (The app's own sound: how many samples it was given, and what it was told.)
        WebSocket.prototype.send = function (text) { if (this === line.device) line.said.push(typeof text === 'string' ? JSON.parse(text) : text.byteLength / 2); else line.sent.push(JSON.parse(text)); };
        function device(told) { line.device.onmessage({ data: told.byteLength === undefined ? JSON.stringify(told) : told }); }
        WebSocket.prototype.close = function () { this.readyState = 3; };
        function drop() { line.socket.readyState = 3; line.socket.onclose(); }
        function hear() { Array.prototype.forEach.call(arguments, function (event) { line.socket.onmessage({ data: JSON.stringify(event) }); }); }
        function connect() { line.socket.readyState = 1; hear({ type: 'session.created' }); }
        globalThis.AudioContext = function () { this.sampleRate = 48000; this.state = 'running'; this.audioWorklet = { addModule: function () { return Promise.resolve(); } }; };
        AudioContext.prototype = {
          resume: function () { return Promise.resolve(); }, close: function () { this.state = 'closed'; line.closed = true; return Promise.resolve(); },
          createMediaStreamSource: function () { return { connect: function () {}, disconnect: function () {} }; },
        };
        globalThis.AudioWorkletNode = function (context, name) {
          var node = this; line[name === 'ts-play' ? 'player' : 'microphone'] = this;
          this.connect = this.disconnect = function () {};
          this.port = { postMessage: function (message) {
            line.said.push(message);
            // What the loudspeaker answers: how much of each item was heard (line.heard, in seconds) before it fell silent.
            if (message.clear) setTimeout(function () { node.port.onmessage({ data: { cleared: message.clear, items: Object.keys(line.heard).map(function (id) { return { id: id, seconds: line.heard[id] }; }) } }); }, 1);
          } };
        };
        function played() { line.player.port.onmessage({ data: { quiet: line.said.filter(function (m) { return !m.clear; }).length } }); }
        var track = { enabled: true, stop: function () { line.stopped = true; } };
        navigator.mediaDevices = { getUserMedia: function () { return Promise.resolve({ getTracks: function () { return [track]; }, getAudioTracks: function () { return [track]; } }); } };
        R['/api/voice/call'] = { url: '/v1/realtime?token=t', sees: true, items: [], session: { type: 'realtime', audio: { input: { transcription: {} } } }, agent: {
          started: 'STARTED', added: 'ADDED', addition: '{request} [{words}]', idle: 'IDLE', stopped: 'STOPPED',
          working: 'WORKING {doing} | {notes}', finished: 'FINISHED {answer}', failed: 'FAILED {answer}' } };
        R['/api/chat/add'] = { read: true };
        var chat = { mount: __page.element('div'), captions: [], asked: [], turn: null, changes: [], messages: [],
          choices: function () { return { voice: 'anna' }; }, history: function () { return chat.messages; },
          caption: function (role) { var it = { role: role, text: '', whole: false }; chat.captions.push(it); return { set: function (text, whole) { it.text = text; it.whole = whole; } }; },
          working: function () { return chat.turn; },
          show: function (request, message) { return message || { role: 'user', content: request, call: 'task' }; },
          ask: function (message) {
            var turn = chat.turn = { asked: message, request: message.content, session: 's1', since: Date.now() };
            turn.finished = new Promise(function (resolve) { turn.end = function (outcome) { chat.turn = null; resolve(outcome); }; });
            chat.asked.push(turn);
          },
          told: function () {},
          stop: function () { chat.stopped = true; chat.turn.end({ stopped: true }); },
          doing: function () { return 'reading a page'; }, notes: function () { return 'It is long.'; },
          changed: function (on, error) { chat.changes.push([on, error]); } };
        var call = null;
        // (A call's timers run as long as it does.)
        function over(value) { call.hangUp(); return value; }
        function dial() { call = TensorSharpVoice.call(chat); return settle(12).then(function () { connect(); return settle(4); }); }
        function speak(id, words) {
          hear({ type: 'input_audio_buffer.speech_started' }, { type: 'input_audio_buffer.speech_stopped' }, { type: 'conversation.item.added', item: { id: id, role: 'user', content: [{ type: 'input_audio' }] } },
            { type: 'conversation.item.input_audio_transcription.completed', item_id: id, transcript: words });
        }
        function reply(id, words) {
          line.reply = 'r' + id;
          hear({ type: 'response.created', response: { id: 'r' + id } }, { type: 'response.output_item.added', item: { id: id, type: 'message' } }, { type: 'response.output_audio_transcript.delta', item_id: id, delta: words },
            { type: 'response.output_audio.delta', item_id: id, delta: 'AAAA' }, { type: 'response.output_audio.done', item_id: id }, { type: 'response.output_audio_transcript.done', item_id: id, transcript: words });
        }
        function done(id) { hear({ type: 'response.done', response: { id: 'r' + id, status: 'completed' } }); played(); }
        function want(name, request) { hear({ type: 'response.function_call_arguments.done', response_id: line.reply, call_id: 'c' + line.sent.length, name: name, arguments: JSON.stringify(request ? { request: request } : {}) }); }
        // What the voice was told, in short: the outputs of its functions, and "speak" where it was asked to say something.
        function told(from) { return line.sent.slice(from || 0).map(function (m) { return m.type === 'response.create' ? 'speak' : m.item && m.item.type === 'function_call_output' ? m.item.output : null; }).filter(Boolean); }

        """ + File.ReadAllText(Path.Combine(Repo, "TensorSharp.Chat", "WebUi", "voice.js"));

    [WebJavaScriptFact]
    public void ACallBeginsWithWhatTheChatWasAbout()
    {
        JsonElement result = Run(Line, """
            globalThis.TensorAgentI18n = { lang: 'ja', strings: {} };
            chat.messages = [{ role: 'user', content: 'Hello.', paths: ['a.png'] }, { role: 'assistant', content: 'Hi!' }, { role: 'user', content: 'Read the page.', call: 'task' }];
            R['/api/voice/call'].items = [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'What was said.' }] }];
            call = TensorSharpVoice.call(chat);
            chat.messages.push({ role: 'user', content: 'typed early', call: 'said' });
            call.say('typed early', chat.messages[3], [], false);
            return settle(12).then(function () {
              // What is said while it connects is not lost.
              line.microphone.port.onmessage({ data: new Float32Array(960) });
              var before = line.sent.length;
              connect();
              return settle(4).then(function () {
                return { before: before, address: line.socket.address, protocols: line.socket.protocols, body: __page.requests('/api/voice/call')[0].body, changes: chat.changes.slice(),
                         kinds: line.sent.map(function (m) { return m.type; }), words: line.sent.filter(function (m) { return m.item; }).map(function (m) { return [m.item.role, m.item.content[0].type, m.item.content[0].text]; }) };
              });
            }).then(function (value) { chat.unheard = function (messages) { value.unheard = messages; }; return over(value); });
            """);

        Assert.Equal("typed early", result.GetProperty("unheard")[0].GetProperty("content").GetString());
        Assert.Equal(0, result.GetProperty("before").GetInt32());
        Assert.Equal("ws://127.0.0.1/v1/realtime?token=t", result.GetProperty("address").GetString());
        Assert.Equal("""["realtime"]""", result.GetProperty("protocols").GetRawText());
        Assert.Equal("""[[true,null]]""", result.GetProperty("changes").GetRawText());
        Assert.Equal("anna", result.GetProperty("body").GetProperty("voice").GetString());
        Assert.Matches(@"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$", result.GetProperty("body").GetProperty("now").GetString());
        Assert.Equal("ja", result.GetProperty("body").GetProperty("language").GetString());
        // The host makes an account of the chat for the voice.
        Assert.Equal("""[{"role":"user","content":"Hello."},{"role":"assistant","content":"Hi!"},{"role":"user","content":"Read the page.","call":"task"}]""",
            result.GetProperty("body").GetProperty("messages").GetRawText());
        Assert.Equal("""["session.update","conversation.item.create","input_audio_buffer.append","conversation.item.create","response.create"]""", result.GetProperty("kinds").GetRawText());
        Assert.Equal("""[["user","input_text","What was said."],["user","input_text","typed early"]]""", result.GetProperty("words").GetRawText());
    }

    [WebJavaScriptFact]
    public void WhatTheAgentComesToIsToldOnceItIsQuiet()
    {
        JsonElement result = Run(Line, """
            var quiet, busy;
            return dial().then(function () {
              speak('u1', 'What does the page say?');
              reply('a1', 'I will look.'); want('ask_agent', 'Read the page.'); done('a1');
              return settle(10);
            }).then(function () {
              // The answer is there while the user speaks: it waits until they have been answered.
              hear({ type: 'input_audio_buffer.speech_started' });
              chat.asked[0].end({ answer: 'It says hello.\n```\ncode\n```' });
              return wait(700);
            }).then(function () {
              busy = told();
              hear({ type: 'input_audio_buffer.speech_stopped' }); reply('a2', 'Sure.'); done('a2');
              return wait(900);
            }).then(function () { return { asked: chat.asked.map(function (a) { return a.request; }), busy: busy, told: told(), said: chat.captions.map(function (c) { return [c.role, c.text, c.whole]; }) }; }).then(over);
            """);

        Assert.Equal("""["Read the page."]""", result.GetProperty("asked").GetRawText());
        Assert.Equal("""["STARTED"]""", result.GetProperty("busy").GetRawText());
        Assert.Equal("""["STARTED","FINISHED It says hello.\n(code)","speak"]""", result.GetProperty("told").GetRawText());
        Assert.Equal("""[["user","What does the page say?",true],["assistant","I will look.",true],["assistant","Sure.",true]]""", result.GetProperty("said").GetRawText());
    }

    /// <summary>The voice's wording of a wish has changed its meaning before: the agent at work also gets the user's own words, those since the last request.</summary>
    [WebJavaScriptFact]
    public void AnAgentAtWorkHearsTheUsersOwnWords()
    {
        JsonElement result = Run(Line, """
            return dial().then(function () {
              speak('u1', 'Add up the squares.'); reply('a1', 'On it.'); want('ask_agent', 'Add up the squares.'); done('a1');
              return settle(10);
            }).then(function () {
              speak('u2', 'The cubes of the squares.'); reply('a2', 'I will tell it.'); want('ask_agent', 'Use cubes.'); done('a2');
              return settle(10);
            }).then(function () {
              // One that ended without having read what was added begins again with it.
              R['/api/chat/add'] = { read: false };
              speak('u3', 'Up to ten.'); reply('a3', 'All right.'); want('ask_agent', 'Up to 10.'); done('a3');
              return settle(10);
            }).then(function () { chat.asked[0].end({ answer: '1' }); return settle(10); }).then(function () {
              return { asked: chat.asked.map(function (a) { return a.asked.content; }), added: __page.requests('/api/chat/add').map(function (c) { return c.body.text; }), told: told() };
            }).then(over);
            """);

        Assert.Equal("""["Use cubes. [The cubes of the squares.]","Up to 10. [Up to ten.]"]""", result.GetProperty("added").GetRawText());
        Assert.Equal("""["Add up the squares.","Up to 10."]""", result.GetProperty("asked").GetRawText());
        Assert.Equal("""["STARTED","ADDED","ADDED"]""", result.GetProperty("told").GetRawText());
    }

    /// <summary>Left to itself the voice asks again and again how far the agent is, and says so each time.</summary>
    [WebJavaScriptFact]
    public void TheVoiceSpeaksOnceAboutWhatItAskedFor()
    {
        JsonElement result = Run(Line, """
            return dial().then(function () {
              want('check_agent');
              speak('u1', 'Read it.'); reply('a1', 'I will.'); want('ask_agent', 'Read it.'); done('a1'); return settle(10);
            }).then(function () {
              // Nobody has said anything for a while: the voice tells how far the agent is, and wants to know it again at once.
              clock -= 21000; return wait(500);
            }).then(function () {
              reply('a2', 'It is reading.'); want('check_agent'); done('a2');
              speak('u2', 'How far is it?'); reply('a3', ''); want('check_agent'); want('check_agent'); done('a3');
              reply('a4', 'It still reads.'); want('check_agent'); done('a4');
              speak('u3', 'Stop it.'); reply('a5', ''); want('stop_agent'); done('a5'); return settle(10);
            }).then(function () { return wait(700); }).then(function () { want('check_agent'); return { told: told(), stopped: chat.stopped }; }).then(over);
            """);

        const string working = "\"WORKING reading a page | It is long.\"";
        Assert.Equal($"""["IDLE","STARTED",{working},"speak",{working},{working},"speak",{working},{working},"STOPPED","speak","IDLE"]""", result.GetProperty("told").GetRawText());
        Assert.True(result.GetProperty("stopped").GetBoolean());
    }

    [WebJavaScriptFact]
    public void AnInterruptedReplyIsWhatWasHeardOfIt()
    {
        JsonElement result = Run(Line, """
            return dial().then(function () {
              reply('a1', 'One two three four five six.');
              line.heard = { a1: 1.2345 };
              hear({ type: 'input_audio_buffer.speech_started' });
              return settle(8);
            }).then(function () {
              var from = line.said.length;
              // What still comes of it is not played.
              hear({ type: 'response.output_audio.delta', item_id: 'a1', delta: 'AAAA' });
              hear({ type: 'conversation.item.retrieved', item: { id: 'a1', content: [{ type: 'output_audio', transcript: 'One two' }] } });
              return { sent: line.sent.slice(-2), after: line.said.length - from, said: chat.captions[0] };
            }).then(over);
            """);

        Assert.Equal("""[{"type":"conversation.item.truncate","item_id":"a1","content_index":0,"audio_end_ms":1234},{"type":"conversation.item.retrieve","item_id":"a1"}]""", result.GetProperty("sent").GetRawText());
        Assert.Equal(0, result.GetProperty("after").GetInt32());
        Assert.Equal("One two", result.GetProperty("said").GetProperty("text").GetString());
    }

    /// <summary>A web view that has no microphone for its page: the app's own is the call's, and its loudspeaker (CallSound.cs). It says how many samples were
    /// heard, which tells what the user knows of a reply that they interrupt.</summary>
    [WebJavaScriptFact]
    public void AnAppsOwnSoundIsTheCalls()
    {
        JsonElement result = Run(Line, """
            navigator.mediaDevices = undefined; globalThis.AudioContext = undefined; globalThis.AudioWorkletNode = undefined;
            chat.sound = '/api/agent/sound?token=t';
            var second = Array(64001).join('A'), all = {};
            function bar() { return chat.mount.children[0].dataset.state; }
            call = TensorSharpVoice.call(chat);
            return settle(12).then(function () {
              all.address = line.device.address; device({ listens: true });
              return settle(12);
            }).then(function () { connect(); return settle(4); }).then(function () {
              device(new ArrayBuffer(960));
              all.heard = line.sent.filter(function (m) { return m.type === 'input_audio_buffer.append'; }).map(function (m) { return m.audio.length; });
              hear({ type: 'response.created', response: { id: 'r1' } }, { type: 'response.output_item.added', item: { id: 'a1', type: 'message' } },
                { type: 'response.output_audio_transcript.delta', item_id: 'a1', delta: 'One two three four.' }, { type: 'response.output_audio.delta', item_id: 'a1', delta: 'AAAA' });
              // (So little may stand still before more has come: it waits.)
              all.first = line.said.slice();
              hear({ type: 'response.output_audio.delta', item_id: 'a1', delta: second }, { type: 'response.output_audio.done', item_id: 'a1' });
              device({ played: 12000 });
              all.speaking = bar();
              hear({ type: 'input_audio_buffer.speech_started' });
              // What was on its way when the loudspeaker was told to fall silent counts, what it says of that later does not.
              device({ played: 12960 }); device({ cleared: 1, played: 14400 });
              return settle(8);
            }).then(function () {
              all.cut = line.sent.slice(-2);
              hear({ type: 'input_audio_buffer.speech_stopped' }, { type: 'response.done', response: { id: 'r1', status: 'cancelled' } });
              reply('a2', 'Yes.');
              hear({ type: 'response.done', response: { id: 'ra2', status: 'completed' } });
              return settle(4);
            }).then(function () {
              var speaking = bar(); device({ played: 1 }); all.after = [speaking, bar()]; all.said = line.said.slice();
              // The microphone is gone: the call says why.
              device({ error: 'It is unplugged.' }); line.device.onclose();
              return settle(4);
            }).then(function () { all.changes = chat.changes; return all; });
            """);

        Assert.Equal("ws://127.0.0.1/api/agent/sound?token=t", result.GetProperty("address").GetString());
        Assert.Equal("[1280]", result.GetProperty("heard").GetRawText());
        Assert.Equal("[]", result.GetProperty("first").GetRawText());
        Assert.Equal("speaking", result.GetProperty("speaking").GetString());
        Assert.Equal("""[{"type":"conversation.item.truncate","item_id":"a1","content_index":0,"audio_end_ms":600},{"type":"conversation.item.retrieve","item_id":"a1"}]""", result.GetProperty("cut").GetRawText());
        Assert.Equal("""["speaking","listening"]""", result.GetProperty("after").GetRawText());
        Assert.Equal("""[1,24000,{"clear":1},1]""", result.GetProperty("said").GetRawText());
        Assert.Equal("""[[true,null],[false,"It is unplugged."]]""", result.GetProperty("changes").GetRawText());
    }

    [WebJavaScriptFact]
    public void ALostConnectionIsTakenUpWithTheChatAsItIs()
    {
        JsonElement result = Run(Line, """
            return dial().then(function () {
              speak('u1', 'Hello.'); reply('a1', 'Hi!'); done('a1');
              chat.messages = [{ role: 'user', content: 'Hello.', call: 'said' }, { role: 'assistant', content: 'Hi!', call: 'said' }];
              R['/api/voice/call'].items = [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'What was said.' }] }];
              drop();
              return wait(250);
            }).then(function () {
              var from = line.sent.length, state = chat.mount.children[0].dataset.state;
              connect();
              return settle(4).then(function () { call.hangUp(); return { asked: __page.requests('/api/voice/call').map(function (r) { return r.body.messages.length; }), sockets: line.sockets.length, state: state, sent: line.sent.slice(from).map(function (m) { return m.item ? m.item.content[0].text : m.type; }),
                changes: chat.changes, bars: chat.mount.children.length, stopped: line.stopped, closed: line.closed }; });
            });
            """);

        Assert.Equal(2, result.GetProperty("sockets").GetInt32());
        Assert.Equal("reconnecting", result.GetProperty("state").GetString());
        Assert.Equal("[0,2]", result.GetProperty("asked").GetRawText());
        Assert.Equal("""["session.update","What was said."]""", result.GetProperty("sent").GetRawText());
        Assert.Equal("""[[true,null],[false,null]]""", result.GetProperty("changes").GetRawText());
        Assert.Equal(0, result.GetProperty("bars").GetInt32());
        Assert.True(result.GetProperty("stopped").GetBoolean() && result.GetProperty("closed").GetBoolean());
    }

    /// <summary>A refusal says why, and is not asked again.</summary>
    [WebJavaScriptFact]
    public void ARefusedCallSaysWhy()
    {
        JsonElement result = Run(Line + "\nR['/api/voice/call'] = { __status: 409, body: { error: 'gemma does not hear.' } };", """
            TensorSharpVoice.call(chat);
            return wait(300).then(function () { return { changes: chat.changes, asked: __page.requests('/api/voice/call').length, sockets: line.sockets.length }; });
            """);

        Assert.Equal("""[[true,null],[false,"gemma does not hear."]]""", result.GetProperty("changes").GetRawText());
        Assert.Equal(1, result.GetProperty("asked").GetInt32());
        Assert.Equal(0, result.GetProperty("sockets").GetInt32());
    }

    /// <summary>The microphone's 48 kHz goes out as 24 kHz: a voice's tone as loud as it was, and nothing of what is above that rate's half.</summary>
    [WebJavaScriptTheory]
    [InlineData(440, 0.99, 1.01)]
    [InlineData(6000, 0.98, 1.02)]
    [InlineData(17000, 0, 0.001)]
    public void WhatTheMicrophoneHearsIsSentAtTheConversationsRate(int hertz, double least, double most)
    {
        JsonElement result = Run(Line, $$"""
            return dial().then(function () {
              var from = line.sent.length;
              for (var at = 0; at < 48000; at += 960)
                line.microphone.port.onmessage({ data: Float32Array.from({ length: 960 }, function (_, i) { return 0.5 * Math.sin(2 * Math.PI * {{hertz}} * (at + i) / 48000); }) });
              var all = [];
              line.sent.slice(from).forEach(function (m) {
                var bytes = atob(m.audio);
                for (var i = 0; i < bytes.length; i += 2) { var v = bytes.charCodeAt(i) | bytes.charCodeAt(i + 1) << 8; all.push((v > 32767 ? v - 65536 : v) / 32768); }
              });
              var middle = all.slice(2400, 21600), power = middle.reduce(function (sum, v) { return sum + v * v; }, 0) / middle.length;
              return { samples: all.length, gain: Math.sqrt(2 * power) / 0.5 };
            }).then(over);
            """);

        Assert.InRange(result.GetProperty("samples").GetInt32(), 23900, 24000);
        Assert.InRange(result.GetProperty("gain").GetDouble(), least, most);
    }
}
