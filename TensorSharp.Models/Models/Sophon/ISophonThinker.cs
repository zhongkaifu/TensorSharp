// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;

using TensorSharp.Models.Architecture;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Video;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// A text model that is Sophon-Realtime's thinker once the project's ear is loaded beside it. What it then does (it hears, takes turns,
    /// speaks) is its <see cref="Sophon"/>'s; without one it is the text model it is, and says so where it is asked.
    /// </summary>
    public interface ISophonThinker : IAudioCapableModel, IAudioEncoderLoader, ISpeechOutputLoader, ISpeechOutputModel, ISpeechSynthesisModel,
        ISpokenTurnModel, ISpokenThoughtModel, ISpeechTranscribingModel, IVoiceCloningModel
    {
        SophonRealtime Sophon { get; }

        // ---- loading

        void IAudioEncoderLoader.LoadAudioEncoder(string mmProjPath) => Sophon.LoadEar(mmProjPath);

        void ISpeechOutputLoader.LoadSpeechOutput(string mmprojPath) => Sophon.LoadSpeech();

        // ---- speaking

        bool ISpeechOutputModel.HasSpeechOutput => Sophon.HasSpeechOutput;

        string ISpeechOutputModel.SpeechOutputUnavailableReason => Sophon.SpeechOutputUnavailableReason;

        IReadOnlyList<string> ISpeechOutputModel.SpeechVoices => Sophon.SpeechVoices;

        int ISpeechOutputModel.SpeechSampleRate => SophonCodecDecoder.SampleRate;

        bool ISpeechOutputModel.IsSpeechVoice(string voice) => Sophon.IsSpeechVoice(voice);

        SpeechReplyPath ISpeechOutputModel.SpeechReplyPathFor(string language) => SpeechReplyPath.Streamed;

        string ISpeechOutputModel.SpeechLanguageOf(string text, string preferred) => Lfm3.Lfm3SpeechPrompt.SpeechLanguageOf(text, preferred);

        ISpokenText ISpeechOutputModel.SpeakText(SpeechReplyOptions options) => Sophon.SpeakText(options);

        string ISpeechOutputModel.SpeechReplyInstruction(SpeechReplyOptions options) => string.Empty;

        int ISpeechOutputModel.SpeechOpeningToken(SpeechReplyMode mode) => -1;

        List<int> ISpeechOutputModel.SpeechSynthesisPrompt(string text, string language, string voice) => throw Sophon.NoDriver();

        SpeechReplyDriver ISpeechOutputModel.CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw Sophon.NoDriver();

        // (A model of the family that is not Sophon has no ear, and none of these.)
        string ISpeechOutputModel.SpokenReplySystemPrompt(string language)
            => Sophon.Ear == null ? null : Sophon.Release.System(SophonCodes.LanguageCode(language));

        string ISpeechOutputModel.AssistantSystemPrompt => Sophon.Ear == null ? null : Sophon.Release.Assistant;

        string ISpeechOutputModel.SpokenReplyToolsPrompt(string language)
            => Sophon.Ear == null ? null : Sophon.Release.Tools(SophonCodes.LanguageCode(language));

        string ISpeechOutputModel.LanguageChangeNote(string language, bool instructed)
            => Sophon.Ear == null ? null : Sophon.Release.LanguageChange(SophonCodes.LanguageCode(language), instructed);

        string ISpeechSynthesisModel.SpeechModelFamily => ((ModelBase)this).Config.Architecture;

        IReadOnlyList<string> ISpeechSynthesisModel.Voices => Sophon.SpeechVoices;

        int ISpeechSynthesisModel.OutputSampleRate => SophonCodecDecoder.SampleRate;

        bool ISpeechSynthesisModel.SpeechSynthesisAvailable => Sophon.HasSpeechOutput;

        string ISpeechSynthesisModel.SpeechSynthesisUnavailableReason => Sophon.SpeechOutputUnavailableReason;

        bool ISpeechSynthesisModel.SupportsSpeed => false;

        bool ISpeechSynthesisModel.SamplesSpeech => true;

        DecodedAudio ISpeechSynthesisModel.Synthesize(string text, SpeechSynthesisOptions options) => Sophon.Synthesize(text, options);

        DecodedAudio ISpeechSynthesisModel.SynthesizeStream(string text, SpeechSynthesisOptions options, Action<float[]> onSamples,
            CancellationToken cancellationToken) => Sophon.Synthesize(text, options, onSamples, cancellationToken);

        // ---- voices from recordings

        bool IVoiceCloningModel.ClonesVoices => Sophon.ClonesVoices;

        string IVoiceCloningModel.VoiceCloningUnavailableReason => Sophon.VoiceCloningUnavailableReason;

        string IVoiceCloningModel.VoiceFormat => SophonRealtime.VoiceFormat;

        (double Least, double Most) IVoiceCloningModel.VoiceSampleSeconds => (SophonRealtime.LeastSampleSeconds, SophonRealtime.MostSampleSeconds);

        float[] IVoiceCloningModel.VoiceOf(DecodedAudio speech) => Sophon.VoiceOf(speech);

        void IVoiceCloningModel.SetClonedVoices(IReadOnlyDictionary<string, float[]> voices) => Sophon.SetClonedVoices(voices);

        // ---- a live conversation

        bool ISpokenTurnModel.JudgesSpokenTurns => Sophon.Ear != null;

        SpokenTurnPolicy ISpokenTurnModel.SpokenTurnPolicy => Sophon.Release.Turns;

        SpokenTurnQuestion ISpokenTurnModel.AskAboutSpokenTurn(string language, string lastReply) => Sophon.AskAboutTurn(language, lastReply);

        SpokenTurnQuestion ISpokenTurnModel.AskWithinConversation() => Sophon.AskWithinConversation();

        bool ISpokenTurnModel.HearsItsOwnReplies => Sophon.Ear != null && Sophon.Release.HearsItsOwnReplies;

        string ISpokenTurnModel.InterruptedReplyMark => SophonTurns.Interrupted;

        SpokenThoughtPolicy ISpokenThoughtModel.SpokenThought => Sophon.Ear == null ? null : Sophon.Release.Thought;

        bool ISpeechTranscribingModel.WritesDownSpeech => Sophon.Ear != null && Sophon.Release.WriteDown != null;

        (string System, string Text) ISpeechTranscribingModel.TranscriptionPrompt(string language) => (Sophon.Release.WriteDown, "");
    }
}
