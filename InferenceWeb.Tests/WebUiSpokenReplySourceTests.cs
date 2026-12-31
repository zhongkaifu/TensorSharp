// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

namespace InferenceWeb.Tests;

/// <summary>
/// The bundled Web UI's spoken replies, read from the asset the server ships (the page has no JavaScript test harness;
/// TensorAgent's page, which has one, runs its half): the toggle is offered only when <c>/api/models</c> says the model
/// speaks, the request carries <c>speech</c> only then, the audio frames play through an AudioContext primed inside the
/// Send click, and the finished reply leaves a player and a download in the bubble and its id and WAV in the history.
/// </summary>
public class WebUiSpokenReplySourceTests
{
    private static string ReadWebUi()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "wwwroot", "index.html");
        Assert.True(File.Exists(path), $"The TensorSharp.Server Web UI was not copied to the test output: {path}");
        return File.ReadAllText(path);
    }

    private static string Between(string source, string startMarker, string endMarker)
    {
        int start = source.IndexOf(startMarker, StringComparison.Ordinal);
        Assert.True(start >= 0, $"Could not find Web UI marker: {startMarker}");
        int end = source.IndexOf(endMarker, start + startMarker.Length, StringComparison.Ordinal);
        Assert.True(end > start, $"Could not find Web UI marker after {startMarker}: {endMarker}");
        return source.Substring(start, end - start);
    }

    [Fact]
    public void TheToggleIsHiddenUntilTheModelCanSpeak()
    {
        string html = ReadWebUi();
        Assert.Contains("<label class=\"reasoning-toggle\" id=\"speech-toggle-label\" style=\"display:none\"", html, StringComparison.Ordinal);
        Assert.Contains("<input type=\"checkbox\" id=\"speech-toggle\" onchange=\"onSpeechToggle()\">", html, StringComparison.Ordinal);
        Assert.Contains("<select id=\"speech-voice\"", html, StringComparison.Ordinal);
        // The capability comes from /api/models and nothing else.
        Assert.Contains("currentSpeechCaps = (data && data.speechOutput && data.speechOutput.available === true) ? data.speechOutput : null;",
            html, StringComparison.Ordinal);
        string paint = Between(html, "function updateSpeechControl()", "function speechRequested()");
        Assert.Contains("label.style.display = 'none';", paint, StringComparison.Ordinal);
        Assert.Contains("toggle.checked = false;", paint, StringComparison.Ordinal);
    }

    [Fact]
    public void OnlyASpokenTurnAsksForSpeech()
    {
        string html = ReadWebUi();
        string request = Between(html, "async function requestAssistantResponse(", "function revertFrom(");
        Assert.Contains("if (spokenTurn) chatPayload.speech = speechRequestField();", request, StringComparison.Ordinal);
        // On a call the voice tells what the agent has answered.
        Assert.Contains("const spokenTurn = !activeCall && speechRequested()", request, StringComparison.Ordinal);
        string field = Between(html, "function speechRequestField()", "let speechAudioContext");
        Assert.Contains("{ voice: voice.value } : true", field, StringComparison.Ordinal);
    }

    /// <summary>A question in English beside a Chinese recording had a model of spoken conversations describe it, in English.</summary>
    [Fact]
    public void ARecordingAloneIsATurnOfTheConversation()
    {
        string html = ReadWebUi();
        Assert.Contains("takesSpokenTurns = !!(data && data.spokenTurns);", html, StringComparison.Ordinal);
        Assert.Contains("if (types.includes('audio')) return takesSpokenTurns ? '' : 'Listen to this audio and describe what you hear.';",
            Between(html, "function describeAttachments()", "function addUserBubble("), StringComparison.Ordinal);
        // It can be sent again as it was, too.
        Assert.Contains("if (!newText && !(takesSpokenTurns && chatHistory[historyIdx].audioPaths)) return;",
            Between(html, "async function submitEdit(historyIdx)", "function abortGeneration()"), StringComparison.Ordinal);
    }

    [Fact]
    public void AudioPlaysAsItArrivesThroughAContextPrimedInTheClick()
    {
        string html = ReadWebUi();
        // Primed in the click's synchronous part, before any await, and from the toggle.
        string send = Between(html, "async function sendMessage()", "const userContent = text || describeAttachments();");
        Assert.Contains("primeSpeechPlayback(true);", send, StringComparison.Ordinal);
        Assert.DoesNotContain("await", send, StringComparison.Ordinal);
        Assert.Contains("function onSpeechToggle() {\n  primeSpeechPlayback();", html, StringComparison.Ordinal);
        string prime = Between(html, "function primeSpeechPlayback(forReply)", "function onSpeechToggle()");
        Assert.Contains("window.AudioContext || window.webkitAudioContext", prime, StringComparison.Ordinal);
        Assert.Contains("wakeSpeechPlayback();", prime, StringComparison.Ordinal);
        string wake = Between(html, "function wakeSpeechPlayback()", "function releaseSpeechPlayback()");
        Assert.Contains("context.state === 'running'", wake, StringComparison.Ordinal);
        Assert.Contains("context.resume()", wake, StringComparison.Ordinal);

        // Each chunk is a buffer scheduled right after the previous one.
        string player = Between(html, "function createLiveSpeech(", "function spokenReplyFileName(");
        Assert.Contains("context.createBuffer(1, samples.length, sampleRate)", player, StringComparison.Ordinal);
        Assert.Contains("source.start(nextAt);", player, StringComparison.Ordinal);
        Assert.Contains("nextAt += buffer.duration;", player, StringComparison.Ordinal);
        Assert.Contains("stop()", player, StringComparison.Ordinal);

        string request = Between(html, "async function requestAssistantResponse(", "function revertFrom(");
        // A chunk that arrives while the context is suspended or interrupted (a call, the tab in the background) resumes it.
        Assert.Contains("if (liveSpeech) { setSpeechSession('playback'); wakeSpeechPlayback(); liveSpeech.push(data.audio, data.sampleRate); }",
            request, StringComparison.Ordinal);
        // A stop of the reply (or a steer, or a new chat) silences it.
        Assert.Contains("if (liveSpeech) liveSpeech.stop();", request, StringComparison.Ordinal);
        Assert.Contains("'\\u25A0 Stop speaking'", request, StringComparison.Ordinal);
        // A spoken turn's notice is shown in the bubble.
        Assert.Contains("appendTurnNotice(speechBubble, data.notice);", request, StringComparison.Ordinal);
    }

    /// <summary>
    /// WebKit plays Web Audio as ambient sound, which an iPhone's Silent mode mutes, while an &lt;audio&gt; element plays as
    /// media: the live chunks were inaudible on a phone set to silent and only the finished reply's player was heard. The
    /// page asks for playback (the Audio Session API) from the Send click, before the context resumes, and with every
    /// chunk; playback does not mix, so once the reply's audio has played (or the request ends with none) it gives the
    /// choice back and lets the context rest, and the user's other audio comes back. The toggle alone asks for nothing.
    /// </summary>
    [Fact]
    public void SpokenRepliesAskForPlaybackWhileTheyPlayAndGiveItBackAfterwards()
    {
        string html = ReadWebUi();
        string session = Between(html, "function setSpeechSession(type)", "function wakeSpeechPlayback()");
        Assert.Contains("const session = navigator.audioSession;", session, StringComparison.Ordinal);
        Assert.Contains("if (!session || (recordingVoice && type !== 'auto')) return;", session, StringComparison.Ordinal);
        Assert.Contains("session.type = type;", session, StringComparison.Ordinal);
        string prime = Between(html, "function primeSpeechPlayback(forReply)", "function onSpeechToggle()");
        int playback = prime.IndexOf("if (forReply) setSpeechSession('playback');", StringComparison.Ordinal);
        Assert.True(playback >= 0 && playback < prime.IndexOf("new Context()", StringComparison.Ordinal),
            "playback is asked for before the AudioContext is created");
        string toggle = Between(html, "function onSpeechToggle()", "function pcm16ToFloats(");
        Assert.Contains("primeSpeechPlayback();", toggle, StringComparison.Ordinal);
        Assert.Contains("if (!speechRequested()) setSpeechSession('auto');", toggle, StringComparison.Ordinal);

        string release = Between(html, "function releaseSpeechPlayback()", "function primeSpeechPlayback(forReply)");
        Assert.Contains("if (activeLiveSpeech && activeLiveSpeech.speaking) return;", release, StringComparison.Ordinal);
        Assert.Contains("setSpeechSession('auto');", release, StringComparison.Ordinal);
        Assert.Contains("context.suspend()", release, StringComparison.Ordinal);
        string player = Between(html, "function createLiveSpeech(", "function spokenReplyFileName(");
        Assert.Contains("if (sources.size === 0) { onState(false); drain(); }", player, StringComparison.Ordinal);
        Assert.Contains("end() { ended = true; drain(); }", player, StringComparison.Ordinal);
        string request = Between(html, "async function requestAssistantResponse(", "function revertFrom(");
        Assert.Contains("releaseSpeechPlayback();", request, StringComparison.Ordinal);
        Assert.Contains("if (liveSpeech) liveSpeech.end(); else releaseSpeechPlayback();", request, StringComparison.Ordinal);

        // A recording (voice.js) has the audio to itself: the reply that sounds stops, and one that begins meanwhile is silent.
        Assert.Contains("if (recordingVoice) { if (activeLiveSpeech) activeLiveSpeech.stop(); setSpeechSession('auto'); }", session, StringComparison.Ordinal);
        Assert.Contains("liveSpeech = activeLiveSpeech = player;\n    if (recordingVoice) player.stop();", request, StringComparison.Ordinal);
    }

    [Fact]
    public void TheFinishedReplyKeepsAPlayerAndADownloadAndTheHistoryKeepsItsIdAndWav()
    {
        string html = ReadWebUi();
        string keep = Between(html, "function appendSpokenReply(", "function appendTurnNotice(");
        Assert.Contains("document.createElement('audio')", keep, StringComparison.Ordinal);
        Assert.Contains("audio.controls = true;", keep, StringComparison.Ordinal);
        Assert.Contains("download.setAttribute('download',", keep, StringComparison.Ordinal);
        Assert.Contains("download.href = message.audioUrl;", keep, StringComparison.Ordinal);

        string request = Between(html, "async function requestAssistantResponse(", "function revertFrom(");
        Assert.Contains("spokenReply = { audioId: data.audioId };", request, StringComparison.Ordinal);
        Assert.Contains("appendSpokenReply(speechBubble, spokenReply);", request, StringComparison.Ordinal);
        Assert.Contains("if (spokenReply) Object.assign(assistantMessage, spokenReply);", request, StringComparison.Ordinal);
        // The player sits outside .bubble-text, which the final render replaces.
        string bubble = Between(html, "function addAssistantBubble()", "function toggleThinking(");
        Assert.Contains("<div class=\"bubble-text\"></div>", bubble, StringComparison.Ordinal);
        Assert.Contains("bubble.insertBefore(box, stats || null);", keep, StringComparison.Ordinal);
    }
}
