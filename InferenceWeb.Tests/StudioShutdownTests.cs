// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using TensorSharp.Studio;

namespace InferenceWeb.Tests;

public sealed class StudioShutdownTests
{
    /// <summary>The context of a thread that waits: what is posted to it never runs.</summary>
    private sealed class WaitingThread : SynchronizationContext
    {
        public override void Post(SendOrPostCallback d, object? state) { }
    }

    [Fact]
    public void AHostMayWaitForTheEndOnTheThreadWhoseContextItIs()
    {
        // An app that quits closes Studio on its main thread and waits there. With an await that wanted to go on in that thread's context,
        // the two waited for each other until the system ended the app, with a crash report.
        string root = Path.Combine(Path.GetTempPath(), "ts-studio-shutdown-" + Guid.NewGuid().ToString("N"));
        try
        {
            var thread = new Thread(() =>
            {
                var service = new StudioService(Path.Combine(root, "studio"), options: new StudioOptions { EnableExternalProcesses = false, MinimumFreeDiskBytes = 0 });
                SynchronizationContext.SetSynchronizationContext(new WaitingThread());
                service.DisposeAsync().AsTask().GetAwaiter().GetResult();
            })
            { IsBackground = true };
            thread.Start();
            Assert.True(thread.Join(TimeSpan.FromSeconds(60)), "closing Studio waits for the thread that waits for it");
        }
        finally
        {
            try { Directory.Delete(root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }
}
