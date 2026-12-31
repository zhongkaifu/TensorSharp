// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Runtime.InteropServices;
using AVFoundation;
using Foundation;
using TensorAgent.Core.Hosting;
using TensorAgent.Core.Localization;
using TensorSharp.Models.Audio;

namespace TensorAgent.Maui.Services;

/// <summary>
/// The microphone and the loudspeaker of a call, through one <see cref="AVAudioEngine"/>: WebKit gives the page of a Mac Catalyst app no microphone, and on
/// the phone too the system can take the voice out of what the microphone hears only where one program plays the one and records the other.
/// </summary>
internal sealed class CallDevice : ICallDevice
{
#if DEBUG
    /// <summary>The folder of the page driver (MainPage.RunPageDriverAsync), whose calls are held without a microphone, and without a sound.</summary>
    private static readonly string? s_driver = Environment.GetEnvironmentVariable("TENSORAGENT_PAGE_DRIVER") is { Length: > 0 } folder ? folder : null;

    /// <summary>They are held with both: what the driver says comes on top of what the microphone hears.</summary>
    private static readonly bool s_aloud = Environment.GetEnvironmentVariable("TENSORAGENT_PAGE_DRIVER_ALOUD") == "1";
#endif

    public async Task<string?> RefusedAsync()
    {
#if DEBUG
        if (s_driver is not null && !s_aloud) return null;
#endif
        if (AVAudioApplication.SharedInstance.RecordPermission != AVAudioApplicationRecordPermission.Denied)
        {
            var asked = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            AVAudioApplication.RequestRecordPermission(asked.SetResult);
            if (await asked.Task) return null;
        }
        return Dictation.TurnedOff(microphone: true);
    }

    public ICallLine Open(bool call, Action<short[]> heard, Action<string> lost) => new Line(call, heard, lost);

    private sealed class Line : ICallLine
    {
        /// <summary>What the tap is asked for. (The system gives 100 ms at a time at the least.)</summary>
        private const uint HeardAtOnce = CallSound.Rate / 50;

        private readonly Lock _gate = new();
        private readonly bool _call;
        private readonly Action<short[]> _heard;
        private readonly Action<string> _lost;
        private readonly AVAudioEngine _engine = new();
        private readonly AVAudioPlayerNode _voice = new();
        private readonly AVAudioFormat _format = new(AVAudioCommonFormat.PCMFloat32, CallSound.Rate, 1, interleaved: false);
        private readonly List<NSObject> _changes = new();
        private bool _listens, _over;

        public Line(bool call, Action<short[]> heard, Action<string> lost)
        {
            _call = call;
            _heard = heard;
            _lost = lost;
            try
            {
                _engine.AttachNode(_voice);
#if DEBUG
                if (s_driver is not null)
                {
                    if (s_aloud) TakeTheMicrophone();
                    else _engine.MainMixerNode.OutputVolume = 0;
                    Task.Run(() => HearTheDriverAsync(s_driver));
                }
                else
#endif
                TakeTheMicrophone();
                Begin();
                // Another microphone or loudspeaker, and the end of a phone call: the engine has stopped. (Not to be begun again within the notice.)
                _changes.Add(AVAudioEngine.Notifications.ObserveConfigurationChange(_engine, (_, _) => Task.Run(BeginAgain)));
                _changes.Add(AVAudioSession.Notifications.ObserveInterruption((_, notice) =>
                {
                    if (notice.InterruptionType == AVAudioSessionInterruptionType.Ended) Task.Run(BeginAgain);
                }));
            }
            catch (Exception ex)
            {
                Dispose();
                if (ex is ObjCRuntime.ObjCException) throw new InvalidOperationException(Failed(ex.Message), ex);
                throw;
            }
        }

        private static string Failed(string reason) => Loc.T("app.dictation.microphoneFailed", ("reason", reason));

        private static void Check(bool done, NSError? error)
        {
            if (!done || error is not null) throw new InvalidOperationException(Failed(error?.LocalizedDescription ?? "?"));
        }

        private void TakeTheMicrophone()
        {
            AVAudioSession session = AVAudioSession.SharedInstance();
            Check(session.SetCategory(AVAudioSessionCategory.PlayAndRecord, _call ? AVAudioSessionMode.VoiceChat : AVAudioSessionMode.Default,
                AVAudioSessionCategoryOptions.DefaultToSpeaker | AVAudioSessionCategoryOptions.AllowBluetooth, out NSError? error), error);
            Check(session.SetActive(true, out error), error);
            if (!session.InputAvailable) throw new InvalidOperationException(Loc.T("voice.microphoneMissing"));
            if (_call) Check(_engine.InputNode.SetVoiceProcessingEnabled(true, out error), error);
            _listens = true;
        }

        /// <summary>Starts the engine. Voice processing is to bring both sides to one format, ours; where the device refuses that, each keeps its own.</summary>
        private void Begin()
        {
            if (_call && _listens)
                try
                {
                    Begin(_format);
                    return;
                }
                catch (Exception ex) when (ex is InvalidOperationException or ObjCRuntime.ObjCException)
                {
                    Console.WriteLine($"TensorAgent: the call's sound at {_format}: {ex.Message}");
                    End();
                }
            Begin(null);
        }

        private void Begin(AVAudioFormat? both)
        {
            if (_listens)
            {
                AVAudioInputNode microphone = _engine.InputNode;
                AVAudioFormat format = both ?? microphone.GetBusOutputFormat(0);
                if (format.ChannelCount == 0 || format.SampleRate == 0) throw new InvalidOperationException(Loc.T("voice.microphoneMissing"));
                StreamingResampler? resampler = format.SampleRate == CallSound.Rate ? null : new StreamingResampler((int)format.SampleRate, CallSound.Rate);
                AVAudioNodeTapBlock tap = (buffer, _) => Hear(buffer, resampler);
                if (OperatingSystem.IsIOSVersionAtLeast(27) || OperatingSystem.IsMacCatalystVersionAtLeast(27))
                    Check(microphone.InstallTapOnBus(0, HeardAtOnce, format, out NSError? refused, tap), refused);
                else
                    microphone.InstallTapOnBus(0, HeardAtOnce, format, tap);
            }
            _engine.Connect(_voice, _engine.MainMixerNode, _format);
            _engine.Connect(_engine.MainMixerNode, _engine.OutputNode, both);
            _engine.Prepare();
            Check(_engine.StartAndReturnError(out NSError? error), error);
            _voice.Play();
        }

        /// <summary>Stops it. What waited to be played counts as heard.</summary>
        private void End()
        {
            if (_listens) _engine.InputNode.RemoveTapOnBus(0);
            _voice.Stop();
            _engine.Stop();
        }

        private void BeginAgain()
        {
            string? problem = null;
            lock (_gate)
            {
                if (_over || _engine.Running) return;
                try
                {
                    End();
                    Begin();
                }
                catch (Exception ex) when (ex is InvalidOperationException or ObjCRuntime.ObjCException)
                {
                    problem = ex is InvalidOperationException ? ex.Message : Failed(ex.Message);
                }
            }
            if (problem is not null) _lost(problem);
        }

        private void Hear(AVAudioPcmBuffer buffer, StreamingResampler? resampler)
        {
            var samples = new float[buffer.FrameLength];
            if (samples.Length == 0) return;
            Marshal.Copy(Marshal.ReadIntPtr(buffer.FloatChannelData), samples, 0, samples.Length);
            if (resampler is not null) samples = resampler.Add(samples);
#if DEBUG
            for (int i = 0; i < samples.Length && _said.TryDequeue(out short said); i++) samples[i] += said / 32768f;
#endif
            _heard(Array.ConvertAll(samples, v => (short)Math.Clamp(MathF.Round(v * 32768f), short.MinValue, short.MaxValue)));
        }

#if DEBUG
        /// <summary>What the driver says, on its way to what the microphone hears next.</summary>
        private readonly System.Collections.Concurrent.ConcurrentQueue<short> _said = new();

        /// <summary>Hears what the driver says, as the microphone would give it: every 100 ms, the last 100 ms. A clip (say-N.pcm, at our rate) is gone from the
        /// folder once it has begun.</summary>
        private async Task HearTheDriverAsync(string folder)
        {
            byte[] clip = [];
            int at = 0;
            using var ticks = new PeriodicTimer(TimeSpan.FromMilliseconds(100));
            while (await ticks.WaitForNextTickAsync() && !_over)
            {
                var piece = new byte[CallSound.Rate / 10 * sizeof(short)];
                int count = Math.Min(piece.Length, clip.Length - at);
                Array.Copy(clip, at, piece, 0, count);
                at += count;
                if (!s_aloud) _heard(MemoryMarshal.Cast<byte, short>(piece).ToArray());
                else foreach (short sample in MemoryMarshal.Cast<byte, short>(piece.AsSpan(0, count)).ToArray()) _said.Enqueue(sample);
                if (at < clip.Length || Directory.GetFiles(folder, "say-*.pcm").FirstOrDefault() is not { } next) continue;
                clip = File.ReadAllBytes(next);
                at = 0;
                File.Delete(next);
            }
        }
#endif

        public void Play(short[] samples, Action played)
        {
            using var buffer = new AVAudioPcmBuffer(_format, (uint)samples.Length) { FrameLength = (uint)samples.Length };
            Marshal.Copy(Array.ConvertAll(samples, v => v / 32768f), 0, Marshal.ReadIntPtr(buffer.FloatChannelData), samples.Length);
            lock (_gate)
                if (!_over) _voice.ScheduleBuffer(buffer, AVAudioPlayerNodeCompletionCallbackType.PlayedBack, _ => played());
        }

        public void Stop()
        {
            lock (_gate)
            {
                if (_over) return;
                _voice.Stop();
                if (_engine.Running) _voice.Play();
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (_over) return;
                _over = true;
            }
            foreach (NSObject change in _changes) change.Dispose();
            try
            {
                End();
                AVAudioSession.SharedInstance().SetActive(false, AVAudioSessionSetActiveOptions.NotifyOthersOnDeactivation, out _);
            }
            catch (ObjCRuntime.ObjCException)
            {
                // It had never begun.
            }
            _voice.Dispose();
            _engine.Dispose();
            _format.Dispose();
        }
    }
}
