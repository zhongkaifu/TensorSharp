// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// The start-up JIT profile's bookkeeping (the test host never starts one: the profile is a process's, started by a
/// host's first line): which starts share a record, and what waits for a recording.
/// </summary>
public sealed class StartupJitProfileTests
{
    [Fact]
    public void StartsThatDifferOnlyInTheirListeningAddressShareARecord()
    {
        string[] first = { "--backend", "ggml_cuda", "--host", "127.0.0.1", "--port", "45985", "--config", "config/gemma-4-e4b.json", "--no-spec" };
        string[] second = { "--backend", "ggml_cuda", "--host", "0.0.0.0", "--port", "5000", "--config", "config/gemma-4-e4b.json", "--no-spec" };
        string[] third = { "--backend", "ggml_cuda", "--urls=http://127.0.0.1:1", "--config", "config/gemma-4-e4b.json", "--no-spec", "--port=7" };

        Assert.Equal(StartupJitProfile.ProfileName("server", first), StartupJitProfile.ProfileName("server", second));
        Assert.Equal(StartupJitProfile.ProfileName("server", first), StartupJitProfile.ProfileName("server", third));
    }

    [Fact]
    public void AnotherModelBackendOrHostHasItsOwnRecord()
    {
        string[] plain = { "--backend", "ggml_cuda", "--config", "config/gemma-4-e4b.json", "--no-spec" };
        string name = StartupJitProfile.ProfileName("server", plain);

        Assert.NotEqual(name, StartupJitProfile.ProfileName("server", new[] { "--backend", "ggml_cuda", "--config", "config/gemma-4-e4b.json" }));
        Assert.NotEqual(name, StartupJitProfile.ProfileName("server", new[] { "--backend", "ggml_metal", "--config", "config/gemma-4-e4b.json", "--no-spec" }));
        Assert.NotEqual(name, StartupJitProfile.ProfileName("server", new[] { "--backend", "ggml_cuda", "--config", "config/qwen4-35b-a3b.json", "--no-spec" }));
        Assert.NotEqual(name, StartupJitProfile.ProfileName("cli", plain));
    }

    [Fact]
    public void ARecordsNameIsAFileNameWhateverTheHostIsCalled()
    {
        string name = StartupJitProfile.ProfileName("../se rver/..", new[] { "--port" });

        Assert.Equal(Path.GetFileName(name), name);
        Assert.StartsWith("server-", name);
        Assert.EndsWith(".jitprofile", name);
        Assert.DoesNotContain(' ', name);
    }

    [Fact]
    public void ARebuiltHostHasItsOwnRecord()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"ts-jit-stamp-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            File.WriteAllBytes(Path.Combine(dir, "TensorSharp.Models.dll"), new byte[100]);
            File.WriteAllBytes(Path.Combine(dir, "Other.dll"), new byte[10]);
            string first = StartupJitProfile.BuildStamp(dir);
            // Another assembly beside the host does not make another build of it; a TensorSharp assembly that changed does.
            File.WriteAllBytes(Path.Combine(dir, "Other.dll"), new byte[20]);
            Assert.Equal(first, StartupJitProfile.BuildStamp(dir));
            File.WriteAllBytes(Path.Combine(dir, "TensorSharp.Models.dll"), new byte[101]);
            string second = StartupJitProfile.BuildStamp(dir);
            Assert.NotEqual(first, second);

            string[] args = { "--backend", "ggml_cuda", "--config", "config/gemma-4-e4b.json" };
            Assert.NotEqual(StartupJitProfile.ProfileName("server", args, first), StartupJitProfile.ProfileName("server", args, second));
            Assert.EndsWith($"-{first}.jitprofile", StartupJitProfile.ProfileName("server", args, first));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void WithoutARecordingTheWaitingWorkRunsAtOnce()
    {
        // The test host records nothing (no host started a profile in this process).
        Assert.False(StartupJitProfile.Recording);
        bool ran = false;
        StartupJitProfile.AfterRecording(() => ran = true);
        Assert.True(ran);
    }
}
