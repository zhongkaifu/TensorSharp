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
/// The page's half of a voice call, run with a stand-in for the voice itself (<c>voice.js</c>, which <c>eng/tests/voice-call.test.mjs</c> tests): the
/// button appears only for a model that can be called, what the voice asks for is a turn of this chat whose request has what was said before it, the
/// voice is told what the turn came to, whoever began it, and what was said is kept in this chat, whatever is opened meanwhile.
/// </summary>
public sealed partial class WebUiPageTests
{
    private const string CalledModel = """
        R['/api/models'] = { loaded: 'sophon.gguf', architecture: 'qwen35', loadedBackend: 'ggml_metal', visionReady: true, spokenTurns: true,
                             calls: { available: true, agent: true, reason: null }, speechOutput: { available: true, voices: ['anna'], reason: null } };
        R['/api/agent/transcript'] = { kept: true };
        document.getElementById('text').value = '';
        var phone = { said: [], unheard: [], hungUp: 0 };
        window.TensorSharpVoice = {
          progress: window.TensorSharpVoice.progress,
          icon: function (button) { button.appendChild(document.createElement('span')); },
          voices: function () {},
          call: function (page) {
            phone.page = page;
            phone.hangUp = function () {
              phone.hungUp++; page.changed(false, null);
              if (phone.unheard.length) page.unheard(phone.unheard.splice(0));
            };
            page.changed(true, null);
            return { say: function (words, message, pictures, files) { phone.said.push([words, message.call, pictures, files]); phone.unheard.push(message); },
                     hangUp: phone.hangUp };
          },
        };
        function pickUp() { __page.byId['call'].dispatch('click'); }
        function send(text) { __page.byId['text'].value = text; __page.byId['send'].dispatch('click'); }
        function say(role, words) { phone.page.caption(role).set(words, true); }
        /** What the voice does with a request when the agent is free. */
        function ask(request) { phone.page.ask(phone.page.show(request)); return phone.page.working().finished; }
        function messages(call) { return call.body.messages.map(function (m) { return [m.role, m.call || null, m.content]; }); }
        function kept() { return messages(__page.requests('/api/agent/transcript').pop()); }
        function history() { return messages({ body: { messages: window.TensorAgent.history() } }); }
        /** The messages in the page, from top to bottom. */
        function shown() {
          return __page.byId['chat'].children.filter(function (n) { return n.classList.contains('turn'); })
            .map(function (n) { return (/call-\w+/.exec(n.className) || [''])[0] + '|' + __page.textOf(n.querySelector('.bubble')); });
        }
        function open(conversation, answer) { R['/api/sessions?conversation=' + conversation] = Object.assign({ sessionId: 's2', conversationId: conversation, think: false, skills: [] }, answer); }
        """;

    [WebJavaScriptTheory]
    [InlineData("calls: { available: true, agent: true, reason: null }", true)]
    [InlineData("calls: { available: false, agent: false, reason: 'gemma does not hear.' }", false)]
    [InlineData("visionReady: true", false)]
    public void OnlyAModelThatCanBeCalledHasThePhone(string calls, bool shown)
    {
        JsonElement result = Run(CalledModel + $"\nR['/api/models'] = {{ loaded: 'm.gguf', architecture: 'qwen35', {calls} }};", """
            return { shown: __page.byId['call'].style.display !== 'none' };
            """);
        Assert.Equal(shown, result.GetProperty("shown").GetBoolean());
    }

    /// <summary>
    /// A call speaks in the picked voice as well, so the voices, and the button that makes one, are there without Speak replies, until the phone is
    /// picked up. Voices that only spoken replies have wait for it.
    /// </summary>
    [WebJavaScriptTheory]
    [InlineData("calls: { available: true, agent: true, reason: null },", "{ leastSeconds: 3, mostSeconds: 12, voices: ['ada'] }", "[[true,true],[true,true],[false,false]]")]
    [InlineData("", "null", "[[false,false],[true,false],[true,false]]")]
    public void TheVoicesAreFoundWithoutSpokenReplies(string calls, string cloning, string shown)
    {
        JsonElement result = Run(CalledModel + $$"""

            R['/api/models'] = { loaded: 'm.gguf', architecture: 'qwen35', {{calls}} speechOutput: { available: true, voices: ['anna', 'ada'], reason: null, cloning: {{cloning}} } };
            """, """
            function seen() { return ['speech-voice', 'speech-voices'].map(function (id) { return __page.byId[id].style.display !== 'none'; }); }
            function speakReplies(on) { __page.byId['speech-toggle'].checked = on; __page.byId['speech-toggle'].dispatch('change'); }
            var without = seen();
            speakReplies(true);
            var withThem = seen();
            pickUp();
            return { shown: [without, withThem, seen()] };
            """);
        Assert.Equal(shown, result.GetProperty("shown").GetRawText());
    }

    /// <summary>The voice stays picked after the next launch, and while a model that does not have it is loaded.</summary>
    [WebJavaScriptFact]
    public void ThePickedVoiceIsKept()
    {
        JsonElement result = Run(CalledModel + """

            R['/api/models'].speechOutput = { available: true, voices: ['anna', 'ada', 'my voice'], reason: null, cloning: null };
            R['/api/agent/settings'] = { maxTokens: 4096, speechVoice: 'my voice' };
            """, """
            function voice() { return phone.page.choices().voice || null; }
            function load(voices) {
              R['/api/models'].speechOutput = { available: true, voices: voices, reason: null, cloning: null };
              window.TensorAgent.refreshModel();
              return settle(10);
            }
            var seen = { shown: __page.byId['speech-voice'].value };
            pickUp();
            seen.called = voice();
            phone.hangUp();
            return load(['female', 'male']).then(function () {
              seen.other = [__page.byId['speech-voice'].value, voice()];
              return load(['anna', 'ada', 'my voice']);
            }).then(function () {
              seen.back = [__page.byId['speech-voice'].value, voice()];
              __page.byId['speech-voice'].value = 'ada';
              __page.byId['speech-voice'].dispatch('change');
              seen.picked = voice();
              return settle(5);
            }).then(function () {
              var saved = __page.requests('/api/agent/settings').filter(function (r) { return r.method === 'POST'; }).pop().body;
              seen.saved = [saved.speechVoice, saved.maxTokens];
              return seen;
            });
            """);
        Assert.False(result.TryGetProperty("error", out JsonElement failure), failure.ToString());
        Assert.Equal("my voice", result.GetProperty("shown").GetString());
        Assert.Equal("my voice", result.GetProperty("called").GetString());
        Assert.Equal("""["female","female"]""", result.GetProperty("other").GetRawText());
        Assert.Equal("""["my voice","my voice"]""", result.GetProperty("back").GetRawText());
        Assert.Equal("ada", result.GetProperty("picked").GetString());
        Assert.Equal("""["ada",4096]""", result.GetProperty("saved").GetRawText());
    }

    [WebJavaScriptFact]
    public void WhatTheVoiceAsksForIsATurnOfTheChat()
    {
        JsonElement result = Run(CalledModel + """
            R['/api/chat'] = { __sse: [{ token: 'It reads ' }, { token: 'Example Domain.' }, { done: true, sessionId: 's1' }], __delay: 1 };
            """, """
            pickUp();
            say('user', 'What is the headline?');
            say('assistant', 'Let me look.');
            say('assistant', '');
            return ask('Read the headline of example.com.').then(function (outcome) {
              say('assistant', 'It reads Example Domain.');
              return settle(5).then(function () {
                var asked = __page.requests('/api/chat')[0];
                return { outcome: outcome, asked: messages(asked), speech: asked.body.speech || null, on: document.body.classList.contains('on-call'),
                         kept: kept(), shown: shown(), idle: phone.page.working() === null };
              });
            });
            """);

        Assert.Equal("""{"answer":"It reads Example Domain."}""", result.GetProperty("outcome").GetRawText());
        Assert.Equal("""[["user","said","What is the headline?"],["assistant","said","Let me look."],["user","task","Read the headline of example.com."]]""",
            result.GetProperty("asked").GetRawText());
        // The voice tells what came of it, not the turn itself.
        Assert.Equal(JsonValueKind.Null, result.GetProperty("speech").ValueKind);
        Assert.True(result.GetProperty("on").GetBoolean());
        Assert.True(result.GetProperty("idle").GetBoolean());
        Assert.EndsWith("""["assistant",null,"It reads Example Domain."],["assistant","said","It reads Example Domain."]]""", result.GetProperty("kept").GetRawText(), StringComparison.Ordinal);
        Assert.Equal(["call-said|What is the headline?", "call-said|Let me look.", "call-task|Agent: Read the headline of example.com.",
            "|It reads Example Domain.", "call-said|It reads Example Domain."], Strings(result, "shown"));
    }

    /// <summary>A task that was typed before the call, or in a chat that was opened again while its agent works, is one the call follows like its own.</summary>
    [WebJavaScriptTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ATurnThatRunsAlreadyIsTheCallsToo(bool reopened)
    {
        JsonElement result = Run(CalledModel + """
            R['/api/chat'] = R['/api/agent/turns/t7'] = { __sse: [{ token: 'At ' }, { token: 'ten.' }, { done: true }], __delay: 20 };
            open('saved', { messages: [{ role: 'user', content: 'When is the train?' }, { role: 'user', content: 'Hello?', call: 'said' }],
                            activeTurn: { id: 't7', running: true, session: 's0', seconds: 90 }, unanswered: 0 });
            """, $$"""
            {{(reopened ? "window.TensorAgent.openConversation('saved'); pickUp();" : "send('When is the train?');")}}
            var early = !!phone.page;
            return settle(5).then(function () {
              pickUp();
              var turn = phone.page.working();
              say('assistant', 'I am looking.');
              return turn.finished.then(function (outcome) {
                return settle(5).then(function () {
                  return { early: early, request: turn.request, asked: turn.asked.content, session: turn.session, seconds: Math.round((Date.now() - turn.since) / 10000) * 10,
                           outcome: outcome, asks: __page.requests('/api/chat').length, history: history(), shown: shown() };
                });
              });
            });
            """);
        // (A chat that is still being opened cannot be called: the page has the messages of the one before it.)
        Assert.False(result.GetProperty("early").GetBoolean());
        Assert.Equal("When is the train?", result.GetProperty("request").GetString());
        Assert.Equal("When is the train?", result.GetProperty("asked").GetString());
        Assert.Equal(reopened ? "s0" : "s1", result.GetProperty("session").GetString());
        Assert.Equal(reopened ? 90 : 0, result.GetProperty("seconds").GetInt32());
        Assert.Equal("""{"answer":"At ten."}""", result.GetProperty("outcome").GetRawText());
        Assert.Equal(reopened ? 0 : 1, result.GetProperty("asks").GetInt32());
        // The answer stands behind what it answers, whatever was said since.
        string hello = reopened ? """["user","said","Hello?"],""" : "";
        Assert.Equal("""[["user",null,"When is the train?"],["assistant",null,"At ten."],""" + hello + """["assistant","said","I am looking."]]""", result.GetProperty("history").GetRawText());
        Assert.Equal(["|When is the train?", "|At ten.", .. reopened ? ["call-said|Hello?"] : Array.Empty<string>(), "call-said|I am looking."], Strings(result, "shown"));
    }

    /// <summary>The call knows which steps the agent has taken, and each once: who comes back to a turn gets all of its frames again.</summary>
    [WebJavaScriptFact]
    public void ACallKnowsTheStepsThatTheAgentHasTaken()
    {
        JsonElement result = Run(CalledModel + $$"""
            var written = [{ tool_progress: 'writing', tool: 'write_file', text: '{' }, { tool_progress: 'running', tool: 'write_file', detail: 'count.py' },
                           { skill_step: 'write_file', agent_id: '/root', ok: true }, { tool_progress: 'finished', tool: 'write_file' }];
            var run = [{ tool_progress: 'running', tool: 'shell', detail: 'python count.py' }, { skill_step: 'read_file', agent_id: '/root/helper', ok: true },
                       { skill_step: 'shell', agent_id: '/root', ok: false }, { tool_progress: 'finished', tool: 'shell' }];
            R['/api/chat'] = { __status: 200, headers: { {{TurnHeader}} }, body: { __sse: written, __then: 'hang' } };
            R['/api/agent/turns'] = { turn: { id: 't1', running: true } };
            R['/api/agent/turns/t1'] = { __sse: written.concat(run, [{ token: 'It failed.' }, { done: true, truncated: false }]) };
            """, """
            window.TensorAgent.__testing.streamTrustMs(50);
            window.TensorAgent.__testing.watchdogMs(60);
            pickUp();
            var over = ask('Count to 300 in a script.'), turn = phone.page.working(), early;
            return settle(5).then(function () { early = turn.progress.told().done; return over; }).then(function (outcome) {
              return { early: early, done: turn.progress.told().done, outcome: outcome, attaches: __page.requests('/api/agent/turns/t1').length };
            });
            """);
        Assert.Equal("write file: count.py", result.GetProperty("early").GetString());
        Assert.Equal(1, result.GetProperty("attaches").GetInt32());
        Assert.Equal("write file: count.py; shell: python count.py (failed)", result.GetProperty("done").GetString());
        Assert.Equal("""{"answer":"It failed."}""", result.GetProperty("outcome").GetRawText());
    }

    /// <summary>What the agent has read while it worked stands before its answer; what it has not is its next task, which is not lost when the call ends before.</summary>
    [WebJavaScriptTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void WhatIsAskedForMeanwhileIsToldOrWaits(bool read)
    {
        JsonElement result = Run(CalledModel + """
            R['/api/chat'] = { __sse: [{ token: 'Done' }, { token: '.' }, { done: true, sessionId: 's1' }], __delay: 30 };
            """, $$"""
            pickUp();
            var first = ask('Make a file.'), turn = phone.page.working(), more, early;
            return settle(5).then(function () {
              more = phone.page.show('Call it b.txt.');
              say('user', 'And thanks.');
              if ({{(read ? "true" : "false")}}) phone.page.told(turn, more);
              return settle(10);
            }).then(function () { early = kept(); phone.hangUp(); return first; }).then(function () {
              if (!{{(read ? "true" : "false")}}) { phone.page.ask(more); return phone.page.working().finished; }
            }).then(function () { return settle(20); }).then(function () {
              return { early: early, asked: __page.requests('/api/chat').map(messages), history: history(), shown: shown() };
            });
            """);
        const string File = """["user","task","Make a file."]""", Name = """["user","task","Call it b.txt."]""", Done = """["assistant",null,"Done."]""", Thanks = """["user","said","And thanks."]""";
        // It is kept at once, not when the turn is over.
        Assert.StartsWith($"[{File},{Name}", result.GetProperty("early").GetRawText(), StringComparison.Ordinal);
        Assert.Equal(read ? $"[[{File}]]" : $"[[{File}],[{File},{Done},{Name}]]", result.GetProperty("asked").GetRawText());
        Assert.Equal(read ? $"[{File},{Name},{Done},{Thanks}]" : $"[{File},{Done},{Name},{Done},{Thanks}]", result.GetProperty("history").GetRawText());
        string[] shown = Strings(result, "shown");
        Assert.Equal(read ? 4 : 5, shown.Length);
        Assert.Equal(read ? "call-task|Agent: Call it b.txt." : "|Done.", shown[1]);
        Assert.Equal("|Done.", shown[^2]);
        Assert.Equal("call-said|And thanks.", shown[^1]);
    }

    [WebJavaScriptFact]
    public void AStoppedOrFailedTurnTellsTheVoice_AndOneThatWasCut()
    {
        JsonElement result = Run(CalledModel + """
            var turns = 0;
            R['/api/chat'] = function () { return [{ __sse: [{ token: 'Well' }], __then: 'hang' }, { __sse: [{ error: 'out of memory', done: true }] },
              { __sse: [{ token: 'Here it' }, { done: true, truncated: true, tokenCount: 2, elapsed: 1, tokPerSec: 2 }] }][turns++]; };
            """, """
            pickUp();
            var first = ask('Write a book.'), stopped, failed;
            return settle(20).then(function () { phone.page.stop(); return first; }).then(function (outcome) { stopped = outcome; return ask('Then a page.'); })
              .then(function (outcome) { failed = outcome; return ask('Then a line.'); })
              .then(function (outcome) { return { stopped: stopped, failed: failed, cut: outcome }; });
            """);
        Assert.Equal("""{"stopped":true}""", result.GetProperty("stopped").GetRawText());
        Assert.Contains("out of memory", result.GetProperty("failed").GetProperty("error").GetString(), StringComparison.Ordinal);
        Assert.Equal("""{"answer":"Here it","cut":true}""", result.GetProperty("cut").GetRawText());
    }

    /// <summary>The model answers what it hears, and may write it down later: the chat shows both in the order in which they were said, so what follows the
    /// user's words waits until there are some.</summary>
    [WebJavaScriptFact]
    public void ACallIsShownInTheOrderInWhichItWasSaid()
    {
        Assert.Contains(".turn.wordless, .turn.wordless ~ * { display: none !important; }",
            File.ReadAllText(Path.Combine(Repo, "TensorAgent", "src", "TensorAgent.Maui", "wwwroot", "index.html")), StringComparison.Ordinal);
        JsonElement result = Run(CalledModel, """
            pickUp();
            // (As that rule has it.)
            function visible() {
              var waits = false;
              return __page.byId['chat'].children.filter(function (n) {
                waits = waits || n.classList.contains('wordless');
                return !waits && n.classList.contains('turn');
              }).map(function (n) { return n.textContent; });
            }
            var first = phone.page.caption('user'), steps = [];
            say('assistant', 'I am on it.'); steps.push(visible());
            first.set('Compare the', false); steps.push(visible());
            first.set('Compare the flights to Rome', true);
            var noise = phone.page.caption('user');
            say('assistant', 'Nothing yet.'); steps.push(visible());
            noise.set('', true); steps.push(visible());
            return settle(10).then(function () { return { steps: steps, kept: kept() }; });
            """);
        Assert.Equal("""
            [[],["Compare the","I am on it."],["Compare the flights to Rome","I am on it."],["Compare the flights to Rome","I am on it.","Nothing yet."]]
            """.Trim(), result.GetProperty("steps").GetRawText());
        Assert.Equal("""[["user","said","Compare the flights to Rome"],["assistant","said","I am on it."],["assistant","said","Nothing yet."]]""", result.GetProperty("kept").GetRawText());
    }

    /// <summary>What is typed during a call is for the voice, and in the chat at once. Hung up, a message is one as ever.</summary>
    [WebJavaScriptFact]
    public void WhatIsTypedDuringACallIsSaidOnIt()
    {
        JsonElement result = Run(CalledModel + """
            R['/api/chat'] = { __sse: [{ token: 'Hi.' }, { done: true, sessionId: 's1' }] };
            """, """
            pickUp();
            send('The code is 4711.');
            window.TensorAgent.addAttachment({ ok: true, file: 'a.pdf', fileName: 'a.pdf', mediaType: 'pdf', url: '/uploads/a.pdf' });
            send('Sum this up.');
            var composer = __page.byId['text'].value, asShown = shown();
            return settle(10).then(function () {
              var during = __page.requests('/api/chat').length, early = kept();
              phone.unheard = [];
              phone.hangUp();
              send('And now?');
              return settle(20).then(function () { return { said: phone.said, composer: composer, shown: asShown, during: during, early: early, after: messages(__page.requests('/api/chat')[0]) }; });
            });
            """);
        Assert.Equal("""[["The code is 4711.","said",[],false],["Sum this up.","said",[],true]]""", result.GetProperty("said").GetRawText());
        Assert.Equal("", result.GetProperty("composer").GetString());
        Assert.Equal(["call-said|The code is 4711.", "call-said|📕 a.pdfSum this up."], Strings(result, "shown"));
        Assert.Equal(0, result.GetProperty("during").GetInt32());
        const string Said = """["user","said","The code is 4711."],["user","said","Sum this up."]""";
        Assert.Equal($"[{Said}]", result.GetProperty("early").GetRawText());
        Assert.Equal($$"""[{{Said}},["user",null,"And now?"]]""", result.GetProperty("after").GetRawText());
    }

    /// <summary>What another app shared stays in the composer until it is sent, whatever is said meanwhile; the host learns that it was.</summary>
    [WebJavaScriptFact]
    public void ASharedDraftIsUsedWhenItIsSaid()
    {
        JsonElement result = Run(CalledModel + """
            R['/api/agent/share/claim'] = function () { return { share: { id: 'shared', text: 'Trains.', attachments: [] } }; };
            """, """
            pickUp();
            say('user', 'Hello?');
            var named = function () { return __page.requests('/api/agent/transcript').map(function (c) { return c.body.shareIds || null; }); };
            return settle(5).then(function () {
              var before = named(), composer = __page.byId['text'].value;
              send(composer);
              return settle(5).then(function () {
                say('user', 'Well?');
                return settle(5);
              }).then(function () { return { before: before, composer: composer, after: named() }; });
            });
            """);
        Assert.Equal("Trains.", result.GetProperty("composer").GetString());
        Assert.Equal("[null]", result.GetProperty("before").GetRawText());
        Assert.Equal("""[null,["shared"],null]""", result.GetProperty("after").GetRawText());
    }

    /// <summary>
    /// What was typed while the call was still connecting, and what the voice had no answer to, is for the agent when the call ends: one request, in
    /// which it is a message like any other. If the host refuses that, the words are in the composer again.
    /// </summary>
    [WebJavaScriptTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void WhatNobodyHasAnsweredIsForTheAgent(bool refused)
    {
        JsonElement result = Run(CalledModel + $$"""
            R['/api/chat'] = {{(refused ? "{ __status: 400, body: { error: 'It cannot see.', code: 'vision_not_ready' } }" : "{ __sse: [{ token: 'Both.' }, { done: true, sessionId: 's1' }] }")}};
            """, """
            pickUp();
            send('One.');
            send('Two.');
            phone.hangUp();
            return settle(30).then(function () {
              var asked = __page.requests('/api/chat');
              return { requests: asked.length, asked: messages(asked[0]), steer: !!asked[0].body.steer, kept: kept(), shown: shown(), composer: __page.byId['text'].value };
            });
            """);
        Assert.Equal(1, result.GetProperty("requests").GetInt32());
        Assert.Equal("""[["user",null,"One."],["user",null,"Two."]]""", result.GetProperty("asked").GetRawText());
        Assert.False(result.GetProperty("steer").GetBoolean());
        Assert.Equal(refused ? "Two." : "", result.GetProperty("composer").GetString());
        string[] shown = Strings(result, "shown");
        Assert.Equal(refused ? ["|One."] : ["|One.", "|Two.", "|Both."], shown.Take(refused ? 1 : 3));
        if (!refused)
            Assert.StartsWith("""[["user",null,"One."],["user",null,"Two."]""", result.GetProperty("kept").GetRawText(), StringComparison.Ordinal);
    }

    /// <summary>... together with what the agent was asked for behind it: that has its answer still to come as well.</summary>
    [WebJavaScriptFact]
    public void WhatNobodyHasAnsweredIsAskedWithWhatStandsBehindIt()
    {
        JsonElement result = Run(CalledModel + """
            var turns = 0;
            R['/api/chat'] = function () { return turns++ === 0 ? { __sse: [], __then: 'hang' } : { __sse: [{ token: 'Both.' }, { done: true, sessionId: 's1' }] }; };
            """, """
            pickUp();
            send('Good morning.');
            ask('Read the news.');
            return settle(10).then(function () { phone.hangUp(); return settle(30); }).then(function () {
              return { asked: __page.requests('/api/chat').map(messages), history: history(), shown: shown() };
            });
            """);
        Assert.Equal("""[[["user","said","Good morning."],["user","task","Read the news."]],[["user",null,"Good morning."],["user","task","Read the news."]]]""", result.GetProperty("asked").GetRawText());
        Assert.Equal("""[["user",null,"Good morning."],["user","task","Read the news."],["assistant",null,"Both."]]""", result.GetProperty("history").GetRawText());
        Assert.Equal("|Both.", Strings(result, "shown")[^1]);
    }

    /// <summary>Another chat is another conversation. What was said, and what the agent is still to do, stays with the chat of the call.</summary>
    [WebJavaScriptFact]
    public void OpeningAnotherChatHangsUpAndKeepsWhatWasSaid()
    {
        JsonElement result = Run(CalledModel + """
            R['/api/chat'] = { __sse: [{ token: 'Well' }], __then: 'hang' };
            open('other', { messages: [{ role: 'user', content: 'Something else.' }, { role: 'assistant', content: 'Yes.' }] });
            var looks = 0;
            R['/api/agent/turns?conversation=c1'] = function () { return { turn: { id: 't1', running: looks++ === 0 } }; };
            """, """
            pickUp();
            ask('Read the news.');
            var turn = phone.page.working(), goesOn, opened;
            return settle(10).then(function () {
              say('user', 'Any news?');
              window.TensorAgent.openConversation('other');
              var waiting = phone.page.show('Trains as well.');
              return settle(10).then(function () {
                opened = kept();
                goesOn = phone.page.working() === turn;
                return turn.finished;
              }).then(function (outcome) {
                phone.page.ask(waiting);
                var next = phone.page.working();
                return next.finished.then(function () {
                  var posts = __page.calls.filter(function (c) { return c.method === 'POST'; }).map(function (c) { return c.url; });
                  return { hungUp: phone.hungUp, on: document.body.classList.contains('on-call'), goesOn: goesOn, looks: looks, outcome: outcome, posts: posts.slice(posts.indexOf('/api/chat') + 1),
                           opened: opened, next: next.request, session: __page.requests('/api/agent/transcript').pop().body.sessionId, asked: __page.requests('/api/chat')[1].body,
                           newest: messages(__page.requests('/api/chat')[1]).pop(), shown: shown(), history: window.TensorAgent.history().length,
                           working: phone.page.working(), generating: window.TensorAgent.isGenerating() };
                });
              });
            });
            """);
        Assert.Equal(1, result.GetProperty("hungUp").GetInt32());
        Assert.False(result.GetProperty("on").GetBoolean());
        // The agent goes on without this page. What waits for it is asked once the host says that it is free, in the chat of the call, whose transcript
        // the host has by then.
        Assert.True(result.GetProperty("goesOn").GetBoolean());
        Assert.Equal(3, result.GetProperty("looks").GetInt32());
        Assert.Equal("""{"left":true}""", result.GetProperty("outcome").GetRawText());
        Assert.Equal("Trains as well.", result.GetProperty("next").GetString());
        string[] posts = Strings(result, "posts");
        Assert.True(Array.IndexOf(posts, "/api/agent/transcript") is var first and >= 0 && first < Array.IndexOf(posts, "/api/sessions?conversation=other")
            && Array.LastIndexOf(posts, "/api/agent/transcript") < Array.IndexOf(posts, "/api/chat"), string.Join(", ", posts));
        Assert.Equal("""[["user","task","Read the news."],["user","said","Any news?"],["user","task","Trains as well."]]""", result.GetProperty("opened").GetRawText());
        Assert.Equal("s1", result.GetProperty("session").GetString());
        Assert.Equal("s1", result.GetProperty("asked").GetProperty("sessionId").GetString());
        Assert.True(result.GetProperty("asked").GetProperty("steer").GetBoolean());
        Assert.Equal("""["user","task","Trains as well."]""", result.GetProperty("newest").GetRawText());
        // Nothing of it is in the other chat.
        Assert.Equal(["|Something else.", "|Yes."], Strings(result, "shown"));
        Assert.Equal(2, result.GetProperty("history").GetInt32());
        Assert.Equal(JsonValueKind.Null, result.GetProperty("working").ValueKind);
        Assert.False(result.GetProperty("generating").GetBoolean());
    }

    /// <summary>A turn that was typed on top of another one brings the transcript as the host has it. What has been said on a call since stays behind that.</summary>
    [WebJavaScriptFact]
    public void WhatWasSaidStaysWhenTheTranscriptComesFromTheHost()
    {
        JsonElement result = Run(CalledModel + """
            var turns = 0;
            R['/api/chat'] = function () {
              return turns++ === 0 ? { __sse: [{ token: 'Part' }], __then: 'hang' }
                : { __delay: 40, __sse: [{ steeringMessages: [{ role: 'user', content: 'Write.' }, { role: 'assistant', content: 'Part one' }, { role: 'user', content: 'Shorter.' }] },
                                         { token: 'Short.' }, { done: true, sessionId: 's1' }] };
            };
            """, """
            send('Write.');
            return settle(10).then(function () {
              send('Shorter.');
              pickUp();
              say('user', 'Are you there?');
              return phone.page.working().finished;
            }).then(function () { return { history: history(), shown: shown() }; });
            """);
        Assert.Equal("""[["user",null,"Write."],["assistant",null,"Part one"],["user",null,"Shorter."],["assistant",null,"Short."],["user","said","Are you there?"]]""",
            result.GetProperty("history").GetRawText());
        Assert.Equal(["|Write.", "|Part one", "|Shorter.", "|Short.", "call-said|Are you there?"], Strings(result, "shown"));
    }
}
