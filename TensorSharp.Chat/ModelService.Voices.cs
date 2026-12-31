// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Video;

namespace TensorSharp.Server
{
    /// <summary>The voices the user made from recordings, which the loaded model speaks with beside its own.</summary>
    public partial class ModelService
    {
        /// <summary>The largest file a voice is made from.</summary>
        internal const long MaxVoiceRecordingBytes = 64L << 20;

        // Voices are added, removed and given to the model one after the other, so that it has those of the last change.
        private readonly object _voicesGate = new();

        // What a model was given last.
        private readonly ConditionalWeakTable<ModelBase, IReadOnlyList<ClonedVoice>> _givenVoices = new();

        private VoiceLibrary _voiceLibrary;

        /// <summary>Where the user's voices are kept; null (the default): the host makes none.</summary>
        public VoiceLibrary VoiceLibrary
        {
            get => _voiceLibrary;
            set
            {
                _voiceLibrary = value;
                GiveVoices();
            }
        }

        private IVoiceCloningModel VoiceCloner => _lifecycle.Model as IVoiceCloningModel;

        /// <summary>Why no voice can be made from a recording now, or null: one can.</summary>
        public string VoiceCloningUnavailableReason => _voiceLibrary == null ? "This host keeps no voices." : _voiceLibrary.LoadError is { } unread ? unread
            : VoiceCloner is { } cloner ? cloner.VoiceCloningUnavailableReason : "The loaded model makes no voices from recordings (Sophon-Realtime does).";

        /// <summary>The seconds of speech a voice is made from.</summary>
        public (double Least, double Most) VoiceSampleSeconds => VoiceCloner?.VoiceSampleSeconds ?? default;

        /// <summary>The user's voices that the loaded model speaks with.</summary>
        public IReadOnlyList<ClonedVoice> ClonedVoices => VoiceCloner is { ClonesVoices: true } cloner && _voiceLibrary is { } library
            ? library.Voices.Where(v => v.Format == cloner.VoiceFormat).ToArray() : Array.Empty<ClonedVoice>();

        /// <summary>Make the voice in a recording (an audio file's bytes) one of the user's. The recording is not kept. What cannot be done (no model
        /// that does it, a name that is taken, too short a recording) throws <see cref="ArgumentException"/> or <see cref="NotSupportedException"/>
        /// with the reason.</summary>
        /// <param name="consent">"true": the caller states that the voice is their own, or that its speaker agreed to this.</param>
        /// <param name="fileName">Its extension tells the format.</param>
        public async Task<ClonedVoice> AddVoiceAsync(string name, string consent, string fileName, Stream recording, CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(recording);
            double most = CheckNewVoice(ref name).VoiceSampleSeconds.Most;
            if (!string.Equals(consent?.Trim(), "true", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("consent must be \"true\": the voice is your own, or its speaker has agreed that you use it here.");
            string extension = Path.GetExtension(fileName);
            if (extension is not { Length: > 1 and <= 8 } || !extension.Skip(1).All(char.IsAsciiLetterOrDigit)) extension = ".wav";
            string file = Path.Combine(Path.GetTempPath(), $"tensorsharp-voice-{Guid.NewGuid():N}{extension}");
            try
            {
                await using (var copy = new FileStream(file, VoiceLibrary.ForTheUserAlone(FileMode.CreateNew)))
                {
                    var buffer = new byte[81920];
                    for (int read; (read = await recording.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0;)
                    {
                        if (copy.Length + read > MaxVoiceRecordingBytes)
                            throw new ArgumentException($"The recording is larger than {MaxVoiceRecordingBytes >> 20} MB; {most} seconds of speech are enough.");
                        await copy.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                    }
                }
                DecodedAudio speech;
                // No more than is used of it, and a second for the resampler to look ahead into: an hour of speech is a small file.
                try { speech = await Task.Run(() => AudioIO.Decode(file, most + 1), cancellationToken).ConfigureAwait(false); }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    throw new ArgumentException($"Could not decode the recording: {ex.Message.Replace(Path.GetFileName(file), Path.GetFileName(fileName))}", ex);
                }
                return await AddVoiceAsync(name, speech).ConfigureAwait(false);
            }
            finally
            {
                File.Delete(file);
            }
        }

        /// <summary>The model that can make a voice called <paramref name="name"/>, or the reason why none can.</summary>
        private IVoiceCloningModel CheckNewVoice(ref string name)
        {
            FollowVoices();
            if (VoiceCloningUnavailableReason is { } reason) throw new NotSupportedException(reason);
            name = name?.Trim();
            if (!VoiceLibrary.IsName(name))
                throw new ArgumentException($"name must be 1 to {VoiceLibrary.MaxNameLength} letters, digits, spaces, hyphens, dots, apostrophes and underscores, and begin with a letter or digit.");
            if (_voiceLibrary.RefusalOf(name) is { } refusal) throw new ArgumentException(refusal);
            IVoiceCloningModel cloner = VoiceCloner ?? throw new ModelUnloadedException();
            if (((ISpeechOutputModel)cloner).IsSpeechVoice(name)) throw new ArgumentException($"There is a voice called '{name}' already.");
            return cloner;
        }

        internal async Task<ClonedVoice> AddVoiceAsync(string name, DecodedAudio speech)
        {
            ArgumentNullException.ThrowIfNull(speech);
            IVoiceCloningModel cloner = CheckNewVoice(ref name);
            var model = (ModelBase)cloner;
            if (!model.TryEnterUse()) throw new ModelUnloadedException();
            try
            {
                var voice = new ClonedVoice(name, cloner.VoiceFormat, await Task.Run(() => cloner.VoiceOf(speech)).ConfigureAwait(false), DateTimeOffset.UtcNow);
                lock (_voicesGate)
                {
                    _voiceLibrary.Add(voice);
                    GiveVoices();
                }
                return voice;
            }
            finally
            {
                model.ExitUse();
            }
        }

        /// <summary>Forget one of the user's voices. A reply that speaks with it goes on to its end. False when there is none of that name.</summary>
        public bool RemoveVoice(string name)
        {
            lock (_voicesGate)
            {
                if (_voiceLibrary?.Remove(name?.Trim()) != true) return false;
                GiveVoices();
                return true;
            }
        }

        /// <summary>The loaded model is given the voices it can use, unless it has them: after a load and after every change. One that is about to be
        /// unloaded is given none.</summary>
        private void GiveVoices()
        {
            lock (_voicesGate)
            {
                if (_lifecycle.Model is not { } model || model is not IVoiceCloningModel cloner || !model.TryEnterUse()) return;
                try
                {
                    IReadOnlyList<ClonedVoice> voices = _voiceLibrary?.Voices ?? Array.Empty<ClonedVoice>();
                    if (!cloner.ClonesVoices || _givenVoices.TryGetValue(model, out var given) && ReferenceEquals(given, voices)) return;
                    cloner.SetClonedVoices(voices.Where(v => v.Format == cloner.VoiceFormat).ToDictionary(v => v.Name, v => v.Vector, StringComparer.OrdinalIgnoreCase));
                    _givenVoices.AddOrUpdate(model, voices);
                }
                finally
                {
                    model.ExitUse();
                }
            }
        }

        /// <summary><see cref="GiveVoices"/> before the model is asked for them: another program may have changed the file. A change that is being made
        /// here gives them itself, and is not waited for.</summary>
        private void FollowVoices()
        {
            if (!Monitor.TryEnter(_voicesGate)) return;
            try { GiveVoices(); }
            finally { Monitor.Exit(_voicesGate); }
        }
    }
}
