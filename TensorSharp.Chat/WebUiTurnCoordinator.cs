// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace TensorSharp.Chat;

/// <summary>
/// Serializes a dedicated chat's requests through cancellation and transcript cleanup.
/// A replacement also cancels requests that are still waiting to start.
/// </summary>
internal sealed class WebUiTurnCoordinator
{
    private readonly object _gate = new();
    private readonly List<Lease> _pending = new();
    private readonly List<(string Id, Task<bool> Read)> _added = new();
    private Task _tail = Task.CompletedTask;
    private TurnAdditions _latest;

    /// <summary>So many of the last additions are known by their ids.</summary>
    private const int MostAdded = 64;

    /// <param name="again">It is the turn before it that begins again, after a fault: its agent is told once more what the user has added to that.</param>
    public async Task<Lease> EnterAsync(bool replaceActive, CancellationToken cancellationToken, bool again = false)
    {
        Task predecessor;
        Lease lease;
        Lease[] interrupted;
        lock (_gate)
        {
            cancellationToken.ThrowIfCancellationRequested();
            interrupted = replaceActive ? _pending.ToArray() : Array.Empty<Lease>();
            predecessor = _tail;
            lease = new Lease(this, cancellationToken);
            _pending.Add(lease);
            _tail = lease.Completion;
        }

        foreach (Lease previous in interrupted)
            previous.Cancel();

        try
        {
            // Even a cancelled waiter keeps its place until its predecessor has
            // finished. Otherwise a third prompt could overtake unfinished cleanup.
            await predecessor.ConfigureAwait(false);
            lease.Token.ThrowIfCancellationRequested();
            lock (_gate)
            {
                if (again && _latest != null)
                    lease.Additions.GoOnFrom(_latest);
                _latest = lease.Additions;
            }
            return lease;
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <summary>Tell the turn that is running more: see <see cref="TurnAdditions"/>.</summary>
    /// <param name="id">What the caller knows this addition by, or null. With the same one it is not said again: the answer is that of the first time, also
    /// after the turn.</param>
    public Task<bool> AddAsync(string text, string id = null)
    {
        lock (_gate)
        {
            if (id != null && _added.Find(added => added.Id == id).Read is { } known)
                return known;
            Lease running = _pending.Find(lease => !lease.Token.IsCancellationRequested);
            Task<bool> read = running == null ? Task.FromResult(false) : running.Additions.AddAsync(text);
            if (id != null)
            {
                if (_added.Count == MostAdded)
                    _added.RemoveAt(0);
                _added.Add((id, read));
            }
            return read;
        }
    }

    private void Exit(Lease lease)
    {
        lock (_gate)
            _pending.Remove(lease);
    }

    internal sealed class Lease : IDisposable
    {
        private readonly WebUiTurnCoordinator _owner;
        private readonly CancellationTokenSource _cancel;
        private readonly TaskCompletionSource _finished = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _disposed;

        internal Lease(WebUiTurnCoordinator owner, CancellationToken cancellationToken)
        {
            _owner = owner;
            _cancel = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            Token = _cancel.Token;
        }

        public CancellationToken Token { get; }
        public TurnAdditions Additions { get; } = new();
        internal Task Completion => _finished.Task;

        internal void Cancel()
        {
            // A finishing predecessor may dispose between our snapshot and cancel.
            try { _cancel.Cancel(); }
            catch (ObjectDisposedException) { }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return;
            _owner.Exit(this);
            Additions.End();
            _cancel.Dispose();
            _finished.TrySetResult();
        }
    }
}

/// <summary>What the user says to a turn while its agent works. The agent reads it with the results of its next tools, or goes on with it
/// where it would have ended.</summary>
internal sealed class TurnAdditions
{
    private readonly object _gate = new();
    private readonly List<(string Text, TaskCompletionSource<bool> Read)> _waiting = new();
    private readonly List<string> _read = new();
    private bool _ended;

    /// <summary>Completes with whether the agent has read it: it has not where the turn ended first.</summary>
    public Task<bool> AddAsync(string text)
    {
        lock (_gate)
        {
            if (_ended)
                return Task.FromResult(false);
            var read = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            _waiting.Add((text, read));
            return read.Task;
        }
    }

    /// <summary>What was said since the last time.</summary>
    public IReadOnlyList<string> Read()
    {
        lock (_gate)
        {
            string[] said = _waiting.Select(waiting => waiting.Text).ToArray();
            _read.AddRange(said);
            Leave(read: true);
            return said;
        }
    }

    /// <summary>All that the agent has read: a turn that begins anew is told it again.</summary>
    public IReadOnlyList<string> ReadBefore
    {
        get
        {
            lock (_gate)
                return _read.ToArray();
        }
    }

    /// <summary>This turn is <paramref name="earlier"/>'s, begun anew.</summary>
    public void GoOnFrom(TurnAdditions earlier)
    {
        IReadOnlyList<string> read = earlier.ReadBefore;
        lock (_gate)
            _read.InsertRange(0, read);
    }

    /// <summary>The turn would end here: false where something has been said that is not read yet.</summary>
    public bool TryEnd()
    {
        lock (_gate)
            return _ended = _ended || _waiting.Count == 0;
    }

    /// <summary>The turn is over.</summary>
    public void End()
    {
        lock (_gate)
        {
            _ended = true;
            Leave(read: false);
        }
    }

    private void Leave(bool read)
    {
        foreach ((_, TaskCompletionSource<bool> waiting) in _waiting)
            waiting.TrySetResult(read);
        _waiting.Clear();
    }
}
