// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Threading;

namespace TensorSharp.Cli;

/// <summary>
/// Ctrl+C during the CLI's one picture or clip (an image or video model loaded with a prompt): the first press cancels
/// <see cref="Token"/>, which the run hands to the model (<c>QwenImageParams.CancellationToken</c>,
/// <c>VideoGenerationParams.CancellationToken</c>) and checks at every step report, so the diffusion runtime stops at its
/// next phase, denoising step or VAE tile row, the run's telemetry records a cancellation and the CLI exits with
/// <see cref="HostExitCodes.Interrupted"/>. A second press ends the process at once, as Ctrl+C always did. Disposing it
/// removes the handler.
/// </summary>
internal sealed class CliMediaInterrupt : IDisposable
{
    private readonly CancellationTokenSource _cancel = new();
    private readonly ConsoleCancelEventHandler _handler;
    private readonly bool _listening;
    private int _presses;
    private int _disposed;

    /// <param name="listen">Install the Ctrl+C handler (false: a test presses <see cref="Interrupt"/> itself).</param>
    internal CliMediaInterrupt(bool listen = true)
    {
        _handler = (_, e) => e.Cancel = Interrupt();
        _listening = listen;
        if (listen) Console.CancelKeyPress += _handler;
    }

    /// <summary>Cancelled by the first Ctrl+C.</summary>
    internal CancellationToken Token => _cancel.Token;

    /// <summary>Whether Ctrl+C stopped the run.</summary>
    internal bool Interrupted => _cancel.IsCancellationRequested;

    /// <summary>
    /// One Ctrl+C: true for the first, which cancels <see cref="Token"/> and keeps the process (the run stops at its next
    /// step); false for any later one, or once the run is over, which leaves the default to end the process.
    /// </summary>
    internal bool Interrupt()
    {
        if (Interlocked.Increment(ref _presses) != 1 || Volatile.Read(ref _disposed) != 0)
            return false;
        Console.Error.WriteLine();
        Console.Error.WriteLine("Stopping at the next step; press Ctrl+C again to quit now.");
        try { _cancel.Cancel(); }
        catch (ObjectDisposedException) { return false; }
        return true;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (_listening) Console.CancelKeyPress -= _handler;
        _cancel.Dispose();
    }
}
