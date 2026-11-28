// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Threading;

namespace TensorSharp.Chat
{
    /// <summary>What a media job makes: the word its refusals use for the model.</summary>
    internal enum MediaJobKind
    {
        Image,
        Video,
    }

    /// <summary>
    /// The picture and clip jobs of one chat service. Each kind keeps its own driver: pictures run first in, first out on
    /// the image queue (<see cref="TensorSharp.Runtime.Scheduling.Diffusion.DiffusionJobQueue"/>), clips one at a time
    /// under the video lock. What they share is here: a job is counted from the moment it is accepted until its worker
    /// has left the model (<see cref="Accept"/>), and its model work runs in a <see cref="MediaJobTurn"/>. A host that
    /// switches models asks <see cref="Active"/> (the chat service's IsGeneratingMedia) before it unloads, because this
    /// work runs on worker threads the text engine's counters do not see. docs/design/diffusion-runtime.md section 3.5.
    /// </summary>
    internal sealed class MediaJobs
    {
        private int _active;

        /// <summary>Jobs accepted whose worker has not left the model yet (waiting or running).</summary>
        public int Active => Volatile.Read(ref _active);

        /// <summary>Count one job from now until the returned ticket is disposed, which its owner does once the job's
        /// worker has left the model (or never started one).</summary>
        public Ticket Accept()
        {
            Interlocked.Increment(ref _active);
            return new Ticket(this);
        }

        /// <summary>One accepted job's place in <see cref="Active"/>; disposing it more than once counts once.</summary>
        public sealed class Ticket : IDisposable
        {
            private MediaJobs _owner;

            internal Ticket(MediaJobs owner) => _owner = owner;

            public void Dispose()
            {
                if (Interlocked.Exchange(ref _owner, null) is { } owner)
                    Interlocked.Decrement(ref owner._active);
            }
        }
    }

    /// <summary>
    /// One media job's turn on its model, from the moment its driver lets it run until it leaves the model: a use of the
    /// model (<see cref="ModelBase.TryEnterUse"/>), which an unload waits for, held together with the model's
    /// <see cref="ModelBase.GpuComputeLock"/>, which the unload takes to dispose. Plug-ins applied, the generation and
    /// whatever the job does with the model afterwards all run with the model alive. A job is refused, with nothing held
    /// (<see cref="MediaModelUnavailableException"/>), when its model was replaced while it waited, or is being unloaded;
    /// a cancelled one does not start. A model that begins unloading while the job runs is waited for: the job finishes
    /// (or stops at its next step if cancelled) and the unload disposes the model after it.
    /// <para>The turn is a <see cref="Monitor"/> on the model's lock: enter and dispose it on one thread, the job's
    /// worker. It does not wait for the driver's own turn (the image queue's order, the video lock): the caller holds
    /// that already.</para>
    /// </summary>
    internal sealed class MediaJobTurn : IDisposable
    {
        /// <summary>The refusal's code (a span's error.type) when the loaded model is no longer the one the job found.</summary>
        public const string RefusedModelChanged = "model_changed";

        /// <summary>The refusal's code when the job's model is being unloaded.</summary>
        public const string RefusedModelUnloading = "model_unloading";

        private readonly MediaJobKind _kind;
        private readonly Action<string> _refused;
        private readonly Action _checkpoint;
        private bool _disposed;

        private MediaJobTurn(ModelBase model, MediaJobKind kind, CancellationToken cancellation, Action<string> refused, Action checkpoint)
        {
            Model = model;
            _kind = kind;
            Cancellation = cancellation;
            _refused = refused;
            _checkpoint = checkpoint;
        }

        /// <summary>The model the job runs on, alive (in use and under its compute lock) for the whole turn.</summary>
        public ModelBase Model { get; }

        /// <summary>The job's cancellation: what the job passes to the model (a parameters object's CancellationToken), so the
        /// diffusion runtime stops at its next phase, step or VAE tile row.</summary>
        public CancellationToken Cancellation { get; }

        /// <summary>
        /// Start <paramref name="kind"/>'s turn on <paramref name="model"/>, in this order: a job cancelled while it waited does
        /// not start (<paramref name="cancelled"/>, then <see cref="OperationCanceledException"/>); a model no longer loaded
        /// (<paramref name="stillLoaded"/> false: switched or unloaded while the job waited) refuses it; a model being
        /// unloaded refuses it; otherwise the use is entered, then the compute lock (waiting for whatever holds it), and a model
        /// that began unloading during that wait still refuses it. Each refusal reports its code to <paramref name="refused"/>
        /// first. <paramref name="checkpoint"/> is the driver's own step checkpoint (the image queue job's, which also gives
        /// waiting compute work its turn), or null for the cancellation alone.
        /// </summary>
        public static MediaJobTurn Enter(ModelBase model, MediaJobKind kind, Func<bool> stillLoaded, CancellationToken cancellation,
            Action<string> refused = null, Action cancelled = null, Action checkpoint = null)
        {
            ArgumentNullException.ThrowIfNull(model);
            if (cancellation.IsCancellationRequested)
            {
                cancelled?.Invoke();
                cancellation.ThrowIfCancellationRequested();
            }
            string noun = Noun(kind);
            if (stillLoaded != null && !stillLoaded())
                throw Refuse(refused, RefusedModelChanged, $"The selected {noun} model changed while generation was queued.");
            if (!model.TryEnterUse())
                throw Refuse(refused, RefusedModelUnloading, $"The {noun} model is being unloaded; retry after loading it.");
            bool locked = false;
            try
            {
                // Disposal takes the same lock after retiring the model: the job keeps it alive through the whole native
                // call, even past the unload's drain timeout.
                Monitor.Enter(model.GpuComputeLock, ref locked);
                var turn = new MediaJobTurn(model, kind, cancellation, refused, checkpoint);
                turn.ThrowIfRetiring();
                return turn;
            }
            catch
            {
                if (locked) Monitor.Exit(model.GpuComputeLock);
                model.ExitUse();
                throw;
            }
        }

        /// <summary>
        /// A step boundary (a host's step callback, or a phase report the generation makes on its own thread): a cancelled
        /// job stops here (<see cref="OperationCanceledException"/>), and the driver's checkpoint gives compute work waiting
        /// for the model its turn. The diffusion runtime checks <see cref="Cancellation"/> itself as well; this keeps the step
        /// callback a place to stop for a model that reports steps without taking the token. Never call it where an exception
        /// cannot unwind the generation (a heartbeat from a timer thread).
        /// </summary>
        public void Checkpoint()
        {
            if (_checkpoint != null) _checkpoint();
            else Cancellation.ThrowIfCancellationRequested();
        }

        /// <summary>Refuse to go on when the model began unloading (after work that ran a while, such as applying plug-ins):
        /// the unload is waiting for this turn, and should not wait for a whole generation it can still be spared.</summary>
        public void ThrowIfRetiring()
        {
            if (Model.IsRetiring)
                throw Refuse(_refused, RefusedModelUnloading, $"The selected {Noun(_kind)} model is being unloaded.");
        }

        /// <summary>Leave the model: the compute lock, then the use (an unload waiting for either goes on).</summary>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            Monitor.Exit(Model.GpuComputeLock);
            Model.ExitUse();
        }

        private static string Noun(MediaJobKind kind) => kind == MediaJobKind.Video ? "video" : "image";

        private static MediaModelUnavailableException Refuse(Action<string> refused, string code, string message)
        {
            refused?.Invoke(code);
            return new MediaModelUnavailableException(code, message);
        }
    }

    /// <summary>
    /// A media job refused before it ran because its model is no longer there to run it: switched while the job waited, or
    /// being unloaded. Nothing of the model was used. An <see cref="InvalidOperationException"/>, as the video routes have
    /// always reported it; the image routes answer it with a 503 (retry once a model is loaded).
    /// </summary>
    internal sealed class MediaModelUnavailableException : InvalidOperationException
    {
        public MediaModelUnavailableException(string code, string message) : base(message) => Code = code;

        /// <summary><see cref="MediaJobTurn.RefusedModelChanged"/> or <see cref="MediaJobTurn.RefusedModelUnloading"/>.</summary>
        public string Code { get; }
    }
}
