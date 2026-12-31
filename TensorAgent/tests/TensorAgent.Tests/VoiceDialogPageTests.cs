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
/// The dialog of the user's voices (<c>TensorSharp.Chat/WebUi/voice.js</c>, the same for TensorSharp.Server.Host's page and this app's) in the app's
/// page, with a stand-in for the microphone: <c>mic</c>, which like WebKit's is not given to a page that has asked for playback.
/// </summary>
public sealed partial class WebUiPageTests
{
    private static string VoiceDialog => FakeAudio + """
        R['/api/models'] = { loaded: 'sophon.gguf', architecture: 'qwen35', loadedBackend: 'ggml_metal', visionReady: true, speechOutput: { available: true,
                             voices: ['anna', 'my voice'], reason: null, cloning: { leastSeconds: 3, mostSeconds: 12, voices: ['my voice'] } } };
        var mic = { on: 0, asked: [], sleeps: false }, session = 'auto', sources = [], paused = 0, later = setTimeout;
        // (What the dialog waits 5 seconds for, a test need not.)
        globalThis.setTimeout = function (action, ms) { return later(action, ms === 5000 ? 60 : ms); };
        globalThis.isSecureContext = true;
        navigator.audioSession = { get type() { return session; }, set type(v) { session = v; } };
        navigator.mediaDevices = { getUserMedia: function () {
          mic.asked.push(session);
          if (session === 'playback') return Promise.reject(Object.assign(new Error('AudioSession category is not compatible with audio capture.'), { name: 'InvalidStateError' }));
          mic.on++;
          var track = { stop: function () { mic.on--; } };
          return Promise.resolve({ getTracks: function () { return [track]; }, getAudioTracks: function () { return [track]; } });
        } };
        AudioContext.prototype.sampleRate = 48000;
        AudioContext.prototype.audioWorklet = { addModule: function () { return Promise.resolve(); } };
        AudioContext.prototype.createMediaStreamSource = function () { if (mic.sleeps) this.state = 'interrupted'; return { connect: function () {}, disconnect: function () {} }; };
        AudioContext.prototype.resume = function () { return mic.sleeps ? new Promise(function () {}) : Promise.resolve(); };
        AudioContext.prototype.close = function () { this.state = 'closed'; return Promise.resolve(); };
        var createSource = AudioContext.prototype.createBufferSource;
        AudioContext.prototype.createBufferSource = function () { var s = createSource.call(this); sources.push(s); return s; };
        globalThis.AudioWorkletNode = function () { mic.node = this; this.port = {}; this.connect = this.disconnect = function () {}; };
        globalThis.Blob = function () {};
        globalThis.URL = { createObjectURL: function () { return 'blob:'; }, revokeObjectURL: function () {} };
        globalThis.CustomEvent = function (type, init) { this.type = type; this.detail = init.detail; };
        document.dispatchEvent = function (event) { document.dispatch(event.type, event); };
        var elements = Object.getPrototypeOf(document.body), create = document.createElement, find = document.querySelectorAll;
        elements.replaceChildren = function () { this.textContent = ''; this.append.apply(this, arguments); };
        elements.pause = function () { paused++; };
        document.createElement = function (tag) { var n = create(tag); if (tag === 'input') n.value = ''; return n; };
        document.querySelectorAll = function (selector) { return selector === 'audio, video' ? __page.byId['chat'].querySelectorAll('audio') : find(selector); };
        function open() { __page.byId['speech-voices'].dispatch('click'); }
        function button(label) { return document.body.querySelectorAll('button').filter(function (b) { return b.textContent.indexOf(label) >= 0; })[0]; }
        function press(label) { button(label).dispatch('click'); }
        function says() { return document.body.querySelector('.ts-voice-status').textContent; }
        function speakReplies() { __page.byId['speech-toggle'].checked = true; __page.byId['speech-toggle'].dispatch('change'); }
        function ask(text) { __page.byId['text'].value = text; __page.byId['send'].dispatch('click'); }

        """ + File.ReadAllText(Path.Combine(Repo, "TensorSharp.Chat", "WebUi", "voice.js"));

    /// <summary>The reply that sounds stops, and nothing sounds or takes the audio while the microphone is on; afterwards replies are heard again.</summary>
    [WebJavaScriptFact]
    public void AVoiceIsRecordedInSilence()
    {
        JsonElement result = Run(VoiceDialog + "\nR['/api/chat'] = { __sse: [" + SpokenFrames + "], __delay: 10 };", """
            var seen = {};
            function sounding() { return scheduled.length ? Promise.resolve() : wait(1).then(sounding); }
            speakReplies();
            ask('Say hello to Anna.');
            return sounding().then(function () {
              seen.before = session;
              var player = document.createElement('audio');
              __page.byId['chat'].appendChild(player);
              open(); press('Record');
              seen.stopped = [!!sources[0].stopped, paused];
              return wait(200);
            }).then(function () {
              // The rest of that reply has come; now another comes.
              ask('And to Ben?');
              return wait(200);
            }).then(function () {
              seen.during = { on: mic.on, session: session, sounded: scheduled.length, asked: mic.asked, turns: __page.requests('/api/chat').length };
              for (var i = 0; i < 200; i++) mic.node.port.onmessage({ data: new Float32Array(960) });
              seen.shows = button('Stop ·').textContent;
              press('Stop ·');
              seen.off = mic.on;
              ask('And to Carl?');
              return wait(200);
            }).then(function () {
              seen.after = { session: session, sounded: scheduled.length };
              seen.errors = __page.errorNotices();
              return seen;
            });
            """);

        Assert.False(result.TryGetProperty("error", out JsonElement failure), failure.ToString());
        Assert.Equal("playback", result.GetProperty("before").GetString());
        Assert.Equal("[true,1]", result.GetProperty("stopped").GetRawText());
        Assert.Equal("""{"on":1,"session":"auto","sounded":1,"asked":["auto"],"turns":2}""", result.GetProperty("during").GetRawText());
        Assert.Contains("4 s", result.GetProperty("shows").GetString(), StringComparison.Ordinal);
        Assert.Equal(0, result.GetProperty("off").GetInt32());
        Assert.Equal("""{"session":"playback","sounded":3}""", result.GetProperty("after").GetRawText());
        Assert.Empty(result.GetProperty("errors").EnumerateArray());
    }

    /// <summary>A phone call keeps the audio: the sound does not resume, nor say that it will not. The microphone is off again, and it can be tried again.</summary>
    [WebJavaScriptFact]
    public void TheMicrophoneIsNotLeftOnWhereTheSoundDoesNotResume()
    {
        JsonElement result = Run(VoiceDialog, """
            mic.sleeps = true;
            speakReplies(); open(); press('Record');
            return settle(10).then(function () {
              var before = [mic.on, button('Record').disabled];
              return wait(150).then(function () {
                var says1 = says(), after = [mic.on, button('Record').disabled];
                mic.sleeps = false;
                press('Record');
                return settle(10).then(function () { return { before: before, after: after, says: says1, again: mic.on }; });
              });
            });
            """);

        Assert.False(result.TryGetProperty("error", out JsonElement failure), failure.ToString());
        Assert.Equal("[1,true]", result.GetProperty("before").GetRawText());
        Assert.Equal("[0,false]", result.GetProperty("after").GetRawText());
        Assert.Equal("The microphone could not be used: interrupted", result.GetProperty("says").GetString());
        Assert.Equal(1, result.GetProperty("again").GetInt32());
    }

    /// <summary>The web view of the app for the Mac offers no microphone at an address where a browser would.</summary>
    [WebJavaScriptTheory]
    [InlineData("true", "This app cannot record here. Choose a recording instead.")]
    [InlineData("false", "The browser lets a page use the microphone only at localhost or over HTTPS.")]
    public void APageWithoutAMicrophoneSaysWhy(string secure, string says)
    {
        JsonElement result = Run(VoiceDialog + $"\ndelete navigator.mediaDevices; globalThis.isSecureContext = {secure};", """
            speakReplies(); open();
            return { says: says(), record: !!button('Record').hidden, choose: !!button('Choose').hidden };
            """);

        Assert.False(result.TryGetProperty("error", out JsonElement failure), failure.ToString());
        Assert.Equal(says, result.GetProperty("says").GetString());
        Assert.True(result.GetProperty("record").GetBoolean());
        Assert.False(result.GetProperty("choose").GetBoolean());
    }

    /// <summary>Deleting is asked about once, for a while (in Safari a button that was clicked does not have the focus to lose), and is not begun twice.</summary>
    [WebJavaScriptFact]
    public void AVoiceIsDeletedOnce()
    {
        JsonElement result = Run(VoiceDialog + """

            var answer;
            R['/api/voices/my%20voice'] = function () { return new Promise(function (resolve) { answer = resolve; }); };
            """, """
            var seen = {};
            function remove() { return document.body.querySelector('.ts-voice-delete'); }
            speakReplies(); open();
            remove().dispatch('click');
            seen.asks = remove().textContent;
            return wait(100).then(function () {
              seen.later = remove().textContent;
              remove().dispatch('click');
              remove().dispatch('blur');
              seen.left = remove().textContent;
              seen.none = __page.requests('/api/voices/my%20voice').length;
              remove().dispatch('click');
              remove().dispatch('click');
              seen.busy = [remove().disabled, button('Record').disabled];
              return settle(5);
            }).then(function () {
              seen.asked = __page.requests('/api/voices/my%20voice').map(function (r) { return r.method; });
              answer({ speechOutput: { available: true, voices: ['anna', 'other'], reason: null, cloning: { leastSeconds: 3, mostSeconds: 12, voices: ['other'] } } });
              return settle(10);
            }).then(function () {
              seen.list = document.body.querySelectorAll('.ts-voice-line').map(function (line) { return line.children[0].textContent; });
              seen.free = [!!remove().disabled, button('Record').disabled];
              return seen;
            });
            """);

        Assert.False(result.TryGetProperty("error", out JsonElement failure), failure.ToString());
        Assert.Equal(("Delete for good?", "Delete", "Delete", 0),
            (result.GetProperty("asks").GetString(), result.GetProperty("later").GetString(), result.GetProperty("left").GetString(), result.GetProperty("none").GetInt32()));
        Assert.Equal("[true,true]", result.GetProperty("busy").GetRawText());
        Assert.Equal("""["DELETE"]""", result.GetProperty("asked").GetRawText());
        Assert.Equal("""["other"]""", result.GetProperty("list").GetRawText());
        Assert.Equal("[false,false]", result.GetProperty("free").GetRawText());
    }
}
