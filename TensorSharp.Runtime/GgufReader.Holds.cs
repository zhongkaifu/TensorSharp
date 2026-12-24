// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Threading;

namespace TensorSharp.Runtime;

public partial class GgufFile
{
    private readonly object _holdLock = new();
    private int _holds;
    private bool _disposeWhenReleased;

    /// <summary>
    /// Keep the file open, its mapping and handles with it, until the result is disposed, whoever disposes the file meanwhile
    /// (it then closes with the last hold): for reads that go on after the loader that opened it has returned. Only positional
    /// reads (<see cref="ReadTensorBytesAt"/>) and the mapping are safe beside the file's other readers.
    /// </summary>
    public IDisposable Hold()
    {
        lock (_holdLock)
        {
            ObjectDisposedException.ThrowIf(_stream == null || _disposeWhenReleased, this);
            _holds++;
        }
        return new FileHold(this);
    }

    private void ReleaseHold()
    {
        lock (_holdLock)
            if (--_holds > 0 || !_disposeWhenReleased) return;
        Close();
    }

    public void Dispose()
    {
        lock (_holdLock)
            if (_holds > 0)
            {
                _disposeWhenReleased = true;
                return;
            }
        Close();
    }

    private sealed class FileHold(GgufFile file) : IDisposable
    {
        private GgufFile? _file = file;
        public void Dispose() => Interlocked.Exchange(ref _file, null)?.ReleaseHold();
    }
}
