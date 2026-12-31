// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Net.Http.Json;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Models;
using TensorSharp.Models.Video;
using TensorSharp.Server;
using TensorSharp.Server.Endpoints;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;

namespace InferenceWeb.Tests;

/// <summary>The voices a user makes from recordings: the file they are kept in, the model that speaks with them, and the routes that make and forget
/// them, on Sophon-Realtime's toy files.</summary>
public sealed class VoiceLibraryTests(SophonV2SyntheticCompanion files) : IClassFixture<SophonV2SyntheticCompanion>, IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-voice-library-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string LibraryFile => Path.Combine(_dir, "kept", VoiceLibrary.FileName);

    private static ClonedVoice Voice(string name, string format = "a", params float[] vector)
        => new(name, format, vector.Length > 0 ? vector : [1.5f, -2f], new DateTimeOffset(2026, 12, 30, 1, 2, 3, TimeSpan.Zero));

    [Fact]
    public void VoicesAreKept()
    {
        VoiceLibrary library = VoiceLibrary.Load(LibraryFile);
        Assert.Empty(library.Voices);
        library.Add(Voice("Anna B.", "a", 0.1f, float.Epsilon, -3e30f));
        library.Add(Voice("王 小明"));
        Assert.Throws<ArgumentException>(() => library.Add(Voice("anna b.")));
        Assert.Throws<ArgumentException>(() => library.Add(Voice("../etc")));
        string[] files = Directory.GetFiles(Path.GetDirectoryName(LibraryFile));
        Assert.Equal(new[] { LibraryFile, LibraryFile + ".lock" }, files.Order(StringComparer.Ordinal));
        if (!OperatingSystem.IsWindows()) Assert.All(files, file => Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(file)));

        VoiceLibrary again = VoiceLibrary.Load(LibraryFile);
        Assert.Null(again.LoadError);
        Assert.Equal(new[] { "Anna B.", "王 小明" }, again.Voices.Select(v => v.Name));
        ClonedVoice anna = again.Find("ANNA b.");
        Assert.Equal(("a", new DateTimeOffset(2026, 12, 30, 1, 2, 3, TimeSpan.Zero)), (anna.Format, anna.Created));
        Assert.Equal(new[] { 0.1f, float.Epsilon, -3e30f }, anna.Vector);
        Assert.False(again.Remove("nobody"));
        Assert.True(again.Remove("anna B."));
        Assert.Equal("王 小明", Assert.Single(VoiceLibrary.Load(LibraryFile).Voices).Name);
    }

    [Theory]
    [InlineData("a", true)]
    [InlineData("My voice 2", true)]
    [InlineData("O'Neil-Smith_3.b", true)]
    [InlineData("王小明", true)]
    [InlineData("José", true)]
    [InlineData("", false)]
    [InlineData(null, false)]
    [InlineData(" a", false)]
    [InlineData("a ", false)]
    [InlineData(".a", false)]
    [InlineData("a/b", false)]
    [InlineData("a\nb", false)]
    [InlineData("a\"b", false)]
    [InlineData("<b>", false)]
    [InlineData("0123456789012345678901234567890123456789", true)]
    [InlineData("01234567890123456789012345678901234567890", false)]
    public void NamesOfVoices(string name, bool good) => Assert.Equal(good, VoiceLibrary.IsName(name));

    /// <summary>A file that cannot be read is the user's all the same: nothing is written over it.</summary>
    [Theory]
    [InlineData("not json")]
    [InlineData("{}")]
    [InlineData("""{"voices": [{"name": "a/b", "format": "a", "created": "2026-12-30T00:00:00Z", "vector": ""}]}""")]
    [InlineData("""{"voices": [{"name": "a", "format": "a", "created": "2026-12-30T00:00:00Z", "vector": "?"}]}""")]
    public void AFileThatCannotBeReadIsLeftAlone(string content)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(LibraryFile));
        File.WriteAllText(LibraryFile, content);
        VoiceLibrary library = VoiceLibrary.Load(LibraryFile);
        Assert.Contains(LibraryFile, library.LoadError);
        Assert.Empty(library.Voices);
        Assert.Equal(library.LoadError, Assert.Throws<InvalidOperationException>(() => library.Add(Voice("b"))).Message);
        Assert.Equal(content, File.ReadAllText(LibraryFile));
        using var service = new ModelService { VoiceLibrary = library };
        Assert.Equal(library.LoadError, service.VoiceCloningUnavailableReason);
    }

    /// <summary>Two servers of one user have one file: each keeps what the other did, and sees it.</summary>
    [Fact]
    public async Task TwoServersShareTheFile()
    {
        VoiceLibrary one = VoiceLibrary.Load(LibraryFile), other = VoiceLibrary.Load(LibraryFile);
        one.Add(Voice("Anna"));
        other.Add(Voice("Bela"));
        Assert.Equal(new[] { "Anna", "Bela" }, one.Voices.Select(v => v.Name));
        Assert.Throws<ArgumentException>(() => one.Add(Voice("bela")));
        Assert.True(one.Remove("Bela"));
        Assert.False(other.Remove("Bela"));
        Assert.Null(other.Find("Bela"));

        await Task.WhenAll(Enumerable.Range(0, 8).Select(i => Task.Run(() => (i % 2 == 0 ? one : other).Add(Voice($"voice {i}")))));
        string[] all = Enumerable.Range(0, 8).Select(i => $"voice {i}").Prepend("Anna").ToArray();
        foreach (VoiceLibrary library in new[] { one, other, VoiceLibrary.Load(LibraryFile) })
            Assert.Equal(all, library.Voices.Select(v => v.Name).Order(StringComparer.Ordinal));
    }

    /// <summary>A change waits for the one that another program is making, though not for ever; a program that died in the middle of one is not waited for.</summary>
    [Fact]
    public async Task AChangeWaitsForItsTurn()
    {
        VoiceLibrary library = VoiceLibrary.Load(LibraryFile);
        Directory.CreateDirectory(Path.GetDirectoryName(LibraryFile));
        FileStream Hold() => new(LibraryFile + ".lock", FileMode.OpenOrCreate, FileAccess.Write, FileShare.None);
        Hold().Dispose();
        library.Add(Voice("Anna"));

        Task adding;
        using (Hold())
        {
            adding = Task.Run(() => library.Add(Voice("Bela")));
            await Task.Delay(200);
            Assert.False(adding.IsCompleted);
            Assert.Equal("Anna", Assert.Single(library.Voices).Name);
        }
        await adding;
        using (Hold())
            Assert.StartsWith("The voices cannot be changed now: ", Assert.Throws<IOException>(() => library.Remove("Anna")).Message);
        Assert.Equal(new[] { "Anna", "Bela" }, library.Voices.Select(v => v.Name));
    }

    [Fact]
    public void ThereIsAnEndToTheVoices()
    {
        VoiceLibrary library = VoiceLibrary.InMemory();
        for (int i = 0; i < VoiceLibrary.MaxVoices; i++) library.Add(Voice($"voice {i}"));
        Assert.Equal("There are 100 voices already, and no more than 100 are kept: delete one first.", Assert.Throws<ArgumentException>(() => library.Add(Voice("Anna"))).Message);
        Assert.True(library.Remove("voice 7"));
        library.Add(Voice("Anna"));
    }

    private ModelService Service(VoiceLibrary library)
    {
        var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => path == files.Thinker ? ModelBase.Create(path, BackendType.Cpu)
            : throw new InvalidDataException("This is no model.")) { VoiceLibrary = library };
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        Assert.True(service.HasSpeechOutput, service.SpeechOutputModel?.SpeechOutputUnavailableReason);
        return service;
    }

    private static MemoryStream Recording(double seconds, int seed = 1, float gain = 1)
    {
        string path = Path.GetTempFileName();
        try
        {
            WavWriter.Write(path, new[] { SophonSyntheticCompanion.Clip(seconds, seed, 24000).Select(v => v * gain).ToArray() }, 24000);
            return new MemoryStream(File.ReadAllBytes(path));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public async Task AServicesVoicesAreItsUsers()
    {
        using (ModelService service = Service(VoiceLibrary.Load(LibraryFile)))
        {
            Assert.Null(service.VoiceCloningUnavailableReason);
            Assert.Equal((3, 12), service.VoiceSampleSeconds);
            async Task Refused(string why, string name, string consent, Stream recording, string file = "a.wav")
            {
                string message = (await Assert.ThrowsAsync<ArgumentException>(() => service.AddVoiceAsync(name, consent, file, recording))).Message;
                Assert.Contains(why, message);
                Assert.DoesNotContain("(Parameter", message);
                Assert.DoesNotContain("tensorsharp-voice-", message);
            }
            await Refused("consent", "Anna", null, Recording(4));
            await Refused("consent", "Anna", "false", Recording(4));
            await Refused("name must be", "a/b", "true", Recording(4));
            await Refused("already", "Chelsie", "true", Recording(4));
            await Refused("the recording has 2.0", "Anna", "true", Recording(2));
            await Refused("too quiet", "Anna", "true", Recording(4, gain: 1e-4f));
            await Refused("too quiet", "Anna", "true", Recording(4, gain: 0));
            foreach (string file in new[] { "a.wav", "a.mp3", "a.ogg", "a.flac", "a", null, "a.b c", "a." + new string('x', 300) })
                await Refused("Could not decode the recording: ", "Anna", "true", new MemoryStream(new byte[5000]), file);
            float[] damaged = SophonSyntheticCompanion.Clip(4, 1, 24000);
            damaged[50_000] = float.NaN;
            await Refused("The recording is damaged: ", "Anna", "true", new MemoryStream(Lfm3AudioFrontEndTests.WavF32(24000, damaged)));
            Assert.False(File.Exists(LibraryFile));

            ClonedVoice anna = await service.AddVoiceAsync(" Anna ", "true", "anna.wav", Recording(4));
            Assert.Equal("Anna", anna.Name);
            Assert.Equal(new[] { "chelsie", "Anna" }, service.SpeechOutputModel.SpeechVoices);
            Assert.True(service.SpeechOutputModel.IsSpeechVoice("anna"));
            await Refused("already", "anna", "true", Recording(4));
            await service.AddVoiceAsync("Bela", "True", "bela.wav", Recording(5, 2));
        }
        VoiceLibrary kept = VoiceLibrary.Load(LibraryFile);
        kept.Add(Voice("Other", "another model's"));
        using (ModelService service = Service(kept))
        {
            // They are there after a restart; a voice another model made is kept and not offered.
            Assert.Equal(new[] { "chelsie", "Anna", "Bela" }, service.SpeechOutputModel.SpeechVoices);
            Assert.True(service.RemoveVoice("ANNA"));
            Assert.False(service.RemoveVoice("Anna"));
            Assert.False(service.RemoveVoice("chelsie"));
            Assert.Equal(new[] { "chelsie", "Bela" }, service.SpeechOutputModel.SpeechVoices);
        }
        Assert.Equal(new[] { "Bela", "Other" }, VoiceLibrary.Load(LibraryFile).Voices.Select(v => v.Name));
    }

    /// <summary>Of a long recording no more is decoded than is used, which changes nothing: a sample at another rate is made from those around it.</summary>
    [Fact]
    public async Task OfALongRecordingTheStartIsUsed()
    {
        using ModelService service = Service(VoiceLibrary.InMemory());
        float[] talk = SophonSyntheticCompanion.Clip(20, 1, 44100);
        async Task<float[]> VoiceOf(string name, float[] samples)
            => (await service.AddVoiceAsync(name, "true", "a.wav", new MemoryStream(Lfm3AudioFrontEndTests.WavF32(44100, samples)))).Vector;
        float[] all = await VoiceOf("all", talk);
        Assert.Equal(all, await VoiceOf("start", talk[..(13 * 44100)]));
        // As if the whole of it had been brought to the encoder's rate.
        var speech = new DecodedAudio { Channels = new[] { talk }, SampleRate = 44100 };
        float[] resampled = Lfm3AudioPreprocessor.ToMono(speech, 24000);
        Assert.Equal(all, (await service.AddVoiceAsync("resampled", new DecodedAudio { Channels = new[] { resampled[..(12 * 24000)] }, SampleRate = 24000 })).Vector);
    }

    /// <summary>A recording is written to a file for its decoder, which nobody else may read, and does not stay.</summary>
    [Fact]
    public async Task ARecordingsFileIsItsUsersAlone()
    {
        using ModelService service = Service(VoiceLibrary.InMemory());
        string ending = Guid.NewGuid().ToString("N")[..6];
        string[] Written() => Directory.GetFiles(Path.GetTempPath(), "tensorsharp-voice-*." + ending);
        UnixFileMode? mode = null;
        using var recording = new WatchedStream(new byte[5000], () =>
        {
            string file = Assert.Single(Written());
            if (!OperatingSystem.IsWindows()) mode = File.GetUnixFileMode(file);
        });
        await Assert.ThrowsAsync<ArgumentException>(() => service.AddVoiceAsync("Anna", "true", "a." + ending, recording));
        if (!OperatingSystem.IsWindows()) Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, mode);
        Assert.Empty(Written());
    }

    /// <summary>Says when it is read.</summary>
    private sealed class WatchedStream(byte[] content, Action read) : MemoryStream(content)
    {
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            read();
            return base.ReadAsync(buffer, cancellationToken);
        }
    }

    /// <summary>A load that fails brings the model before it back, and its user's voices with it.</summary>
    [Fact]
    public async Task VoicesOutliveALoadThatFails()
    {
        using ModelService service = Service(VoiceLibrary.InMemory());
        await service.AddVoiceAsync("Anna", "true", "a.wav", Recording(4));
        string other = Path.Combine(_dir, "other.gguf");
        File.Copy(files.Thinker, other);
        ModelBase before = service.Model;
        Assert.Equal("This is no model.", Assert.Throws<InvalidDataException>(() => service.LoadModel(other, null, "cpu")).Message);
        Assert.NotSame(before, service.Model);
        Assert.Equal(new[] { "chelsie", "Anna" }, ((TensorSharp.Models.Audio.ISpeechOutputModel)service.Model).SpeechVoices);
    }

    /// <summary>What a user, or another server, does to the file is heard without a restart.</summary>
    [Fact]
    public async Task TheFileIsReadAgain()
    {
        using ModelService service = Service(VoiceLibrary.Load(LibraryFile));
        Assert.Equal("Anna", (await service.AddVoiceAsync("Anna", "true", "a.wav", Recording(4))).Name);
        string good = File.ReadAllText(LibraryFile);
        // Broken, it keeps no voice from being spoken with, and none can be made or deleted.
        File.WriteAllText(LibraryFile, good[..^3]);
        Assert.Contains("fix or delete it", service.VoiceCloningUnavailableReason);
        Assert.Contains("fix or delete it", (await Assert.ThrowsAsync<NotSupportedException>(() => service.AddVoiceAsync("Bela", "true", "a.wav", Recording(4)))).Message);
        Assert.Contains("fix or delete it", Assert.Throws<InvalidOperationException>(() => service.RemoveVoice("Anna")).Message);
        Assert.Equal(good[..^3], File.ReadAllText(LibraryFile));
        Assert.Equal(new[] { "chelsie", "Anna" }, service.SpeechOutputModel.SpeechVoices);

        File.WriteAllText(LibraryFile, good.Replace("\"Anna\"", "\"Bela\""));
        Assert.Null(service.VoiceCloningUnavailableReason);
        Assert.Equal(new[] { "chelsie", "Bela" }, service.SpeechOutputModel.SpeechVoices);
        Assert.Equal("Bela", Assert.Single(service.ClonedVoices).Name);
        File.Delete(LibraryFile);
        Assert.Equal(new[] { "chelsie" }, service.SpeechOutputModel.SpeechVoices);
    }

    /// <summary>Two voices of one name, which only somebody else can have written: the first is spoken with, the log says so, and neither is lost.</summary>
    [Fact]
    public async Task OfTwoVoicesOfOneNameTheFirstIsUsed()
    {
        ClonedVoice anna;
        using (ModelService service = Service(VoiceLibrary.Load(LibraryFile)))
        {
            anna = await service.AddVoiceAsync("Anna", "true", "a.wav", Recording(4));
            await service.AddVoiceAsync("Bela", "true", "b.wav", Recording(5, 2));
        }
        File.WriteAllText(LibraryFile, File.ReadAllText(LibraryFile).Replace("\"Bela\"", "\"ANNA\""));
        var log = new LoraRecordingLogger();
        VoiceLibrary library = VoiceLibrary.Load(LibraryFile, log);
        using (ModelService service = Service(library))
        {
            Assert.Equal(new[] { "chelsie", "Anna" }, service.SpeechOutputModel.SpeechVoices);
            Assert.Equal(anna.Vector, Assert.Single(service.ClonedVoices).Vector);
        }
        Assert.Contains("ANNA more than once", Assert.Single(log.Entries).Message);

        string[] Kept()
        {
            using JsonDocument file = JsonDocument.Parse(File.ReadAllText(LibraryFile));
            return file.RootElement.GetProperty("voices").EnumerateArray().Select(v => v.GetProperty("name").GetString()).ToArray();
        }
        library.Add(Voice("Other"));
        Assert.Equal(new[] { "Anna", "ANNA", "Other" }, Kept());
        Assert.True(library.Remove("anna"));
        Assert.Equal(new[] { "Other" }, Kept());
    }

    /// <summary>Voices that come and go at once, from two servers' libraries: the model ends up with those that are kept.</summary>
    [Fact]
    public async Task TheModelHasTheVoicesThatAreKept()
    {
        using ModelService service = Service(VoiceLibrary.Load(LibraryFile));
        VoiceLibrary other = VoiceLibrary.Load(LibraryFile);
        await service.AddVoiceAsync("voice 0", "true", "a.wav", Recording(4));
        float[] vector = other.Find("voice 0").Vector;
        string format = other.Find("voice 0").Format;
        await Task.WhenAll(Enumerable.Range(1, 6).Select(i => Task.Run(async () =>
        {
            if (i % 3 == 0) other.Add(Voice($"voice {i}", format, vector));
            else await service.AddVoiceAsync($"voice {i}", "true", "a.wav", Recording(4, i));
            if (i % 2 == 0) Assert.True(service.RemoveVoice($"voice {i}"));
        })));
        Assert.Equal(new[] { "voice 0", "voice 1", "voice 3", "voice 5" }, other.Voices.Select(v => v.Name).Order(StringComparer.Ordinal));
        Assert.Equal(other.Voices.Select(v => v.Name).Prepend("chelsie").Order(StringComparer.Ordinal), service.SpeechOutputModel.SpeechVoices.Order(StringComparer.Ordinal));
    }

    [Fact]
    public async Task AServiceWithoutALibraryMakesNone()
    {
        using ModelService service = Service(null);
        Assert.Equal("This host keeps no voices.", service.VoiceCloningUnavailableReason);
        await Assert.ThrowsAsync<NotSupportedException>(() => service.AddVoiceAsync("Anna", "true", "a.wav", Recording(4)));
        Assert.False(service.RemoveVoice("Anna"));
        using var unloaded = new ModelService { VoiceLibrary = VoiceLibrary.InMemory() };
        Assert.Contains("Sophon-Realtime", unloaded.VoiceCloningUnavailableReason);
        // A voice can be deleted whichever model is loaded, and without one.
        unloaded.VoiceLibrary.Add(Voice("Anna"));
        Assert.True(unloaded.RemoveVoice("anna"));
        Assert.Empty(unloaded.VoiceLibrary.Voices);
    }

    private static MultipartFormDataContent Form(string file, Stream recording, string name, string consent)
    {
        var form = new MultipartFormDataContent();
        if (name != null) form.Add(new StringContent(name), "name");
        if (consent != null) form.Add(new StringContent(consent), "consent");
        if (recording != null) form.Add(new StreamContent(recording), file, "sample.wav");
        return form;
    }

    /// <summary>A server with OpenAI's audio routes and the page's.</summary>
    private async Task<WebApplication> Serve(ModelService service, long? mostBody = null)
    {
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--model", files.Thinker, "--backend", "cpu", "--no-skills" }, _dir);
        WebApplicationBuilder builder = WebApplication.CreateBuilder(new WebApplicationOptions { EnvironmentName = "Production" });
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls("http://127.0.0.1:0").ConfigureKestrel(kestrel => kestrel.Limits.MaxRequestBodySize = mostBody);
        builder.Services.AddSingleton(service);
        builder.Services.AddSingleton(new AudioAdapter(service, NullLoggerFactory.Instance));
        builder.Services.AddSingleton(new WebUiAdapter(service, new SessionManager(), options, new UploadStoragePolicy(Path.Combine(_dir, "uploads")),
            new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() }), null, null, null, NullLoggerFactory.Instance));
        WebApplication app = builder.Build();
        app.MapAudioEndpoints();
        app.MapWebUiEndpoints();
        await app.StartAsync();
        return app;
    }

    [Fact]
    public async Task TheRoutes()
    {
        using ModelService service = Service(VoiceLibrary.InMemory());
        await using WebApplication app = await Serve(service);
        using var client = new HttpClient { BaseAddress = new Uri(app.Urls.First()) };
        async Task<(int Status, JsonElement Body)> Send(Task<HttpResponseMessage> sending)
        {
            using HttpResponseMessage response = await sending;
            return ((int)response.StatusCode, await response.Content.ReadFromJsonAsync<JsonElement>());
        }

        (int status, JsonElement body) = await Send(client.PostAsync("/v1/audio/voices", Form("audio_sample", Recording(4), "Anna", "true")));
        Assert.Equal((200, "Anna", "audio.voice", "Anna"), (status, body.GetProperty("id").GetString(), body.GetProperty("object").GetString(), body.GetProperty("name").GetString()));
        Assert.InRange(body.GetProperty("created_at").GetInt64(), DateTimeOffset.UtcNow.ToUnixTimeSeconds() - 60, DateTimeOffset.UtcNow.ToUnixTimeSeconds());
        foreach ((string file, Stream recording, string name, string consent, string why) in new[]
        {
            ("audio_sample", Recording(4), "Bela", "cons_123", "consent"), ("audio_sample", Recording(4), "Anna", "true", "already"),
            ("recording", Recording(4), "Bela", "true", "audio_sample"), ("audio_sample", Recording(1), "Bela", "true", "3 to 12 seconds"),
        })
        {
            (status, body) = await Send(client.PostAsync("/v1/audio/voices", Form(file, recording, name, consent)));
            Assert.Equal(400, status);
            Assert.Contains(why, body.GetProperty("error").GetProperty("message").GetString());
        }
        (status, body) = await Send(client.PostAsJsonAsync("/v1/audio/voices", new { name = "Bela" }));
        Assert.Equal(400, status);

        (status, body) = await Send(client.GetAsync("/v1/audio/voices"));
        Assert.Equal(new[] { ("chelsie", false), ("Anna", true) }, body.GetProperty("data").EnumerateArray().Select(v => (v.GetProperty("id").GetString(), v.TryGetProperty("created_at", out _))));

        // A text is read with it, named either way OpenAI names one.
        byte[][] read = new byte[3][];
        object[] voices = { "anna", new { id = "Anna" }, "chelsie" };
        for (int i = 0; i < voices.Length; i++)
        {
            using HttpResponseMessage speech = await client.PostAsJsonAsync("/v1/audio/speech", new { input = "Two or three.", voice = voices[i], response_format = "pcm", temperature = 0 });
            Assert.True(speech.IsSuccessStatusCode, await speech.Content.ReadAsStringAsync());
            read[i] = await speech.Content.ReadAsByteArrayAsync();
        }
        // (How many frames of speech are decoded at once depends on the clock, and the last bit of a sample on that.)
        Assert.InRange(Apart(read[0], read[1]), 0, 2);
        Assert.True(Apart(read[0], read[2]) > 2);
        (status, _) = await Send(client.PostAsJsonAsync("/v1/audio/speech", new { input = "Two.", voice = new { id = "Nobody" } }));
        Assert.Equal(400, status);

        (status, body) = await Send(client.DeleteAsync("/v1/audio/voices/Anna"));
        Assert.Equal((200, true), (status, body.GetProperty("deleted").GetBoolean()));
        (status, _) = await Send(client.DeleteAsync("/v1/audio/voices/Anna"));
        Assert.Equal(404, status);
        (status, _) = await Send(client.DeleteAsync("/v1/audio/voices/chelsie"));
        Assert.Equal(404, status);

        // The page's.
        (status, body) = await Send(client.PostAsync("/api/voices", Form("recording", Recording(4), "My voice", "true")));
        Assert.Equal((200, "My voice"), (status, body.GetProperty("name").GetString()));
        Assert.Equal(new[] { "chelsie", "My voice" }, body.GetProperty("speechOutput").GetProperty("voices").EnumerateArray().Select(v => v.GetString()));
        (status, body) = await Send(client.PostAsync("/api/voices", Form("recording", Recording(1), "Other", "true")));
        Assert.Equal(400, status);
        Assert.Contains("3 to 12 seconds", body.GetProperty("error").GetString());
        (status, body) = await Send(client.DeleteAsync("/api/voices/my%20voice"));
        Assert.Equal((200, 1), (status, body.GetProperty("speechOutput").GetProperty("voices").GetArrayLength()));
        (status, _) = await Send(client.DeleteAsync("/api/voices/my%20voice"));
        Assert.Equal(404, status);
    }

    /// <summary>What an error says on each of the two: OpenAI's shape and the page's.</summary>
    private static string Reason(JsonElement body)
        => body.GetProperty("error") is { ValueKind: JsonValueKind.Object } error ? error.GetProperty("message").GetString() : body.GetProperty("error").GetString();

    /// <summary>A page of another site can have its visitor's browser send anything here. It changes no voices; this server's page does, and a program.</summary>
    [Theory]
    [InlineData(null, null, true)]
    [InlineData("http://{0}", null, true)]
    [InlineData("https://{0}", null, true)]                        // through a proxy that speaks TLS for this server
    [InlineData("https://voices.example", "same-origin", true)]    // and that calls it by another name than its visitors do
    [InlineData("https://voices.example", null, false)]
    [InlineData("https://voices.example", "cross-site", false)]
    [InlineData("http://127.0.0.1:1", "same-site", false)]
    [InlineData("null", null, false)]
    public async Task OnlyThisServersPageChangesVoices(string origin, string site, bool may)
    {
        VoiceLibrary library = VoiceLibrary.InMemory();
        using var service = new ModelService { VoiceLibrary = library };
        await using WebApplication app = await Serve(service);
        using var client = new HttpClient { BaseAddress = new Uri(app.Urls.First()) };
        if (origin != null) client.DefaultRequestHeaders.Add("Origin", string.Format(origin, client.BaseAddress.Authority));
        if (site != null) client.DefaultRequestHeaders.Add("Sec-Fetch-Site", site);
        foreach (string route in new[] { "/v1/audio/voices", "/api/voices" })
        {
            library.Add(Voice("Anna"));
            using HttpResponseMessage added = await client.PostAsync(route, Form("audio_sample", Recording(4), "Bela", "true"));
            // (Of those that may, no model is there to make one.)
            Assert.Equal(may ? 400 : 403, (int)added.StatusCode);
            using HttpResponseMessage deleted = await client.DeleteAsync(route + "/Anna");
            Assert.Equal(may ? 200 : 403, (int)deleted.StatusCode);
            if (!may) Assert.Contains("this server's own page", Reason(await deleted.Content.ReadFromJsonAsync<JsonElement>()));
            Assert.Equal(!may, library.Remove("Anna"));
        }
    }

    /// <summary>A form that is damaged or too large is its sender's mistake, and is answered with what was wrong.</summary>
    [Fact]
    public async Task FormsThatCannotBeRead()
    {
        using var service = new ModelService { VoiceLibrary = VoiceLibrary.InMemory() };
        await using WebApplication app = await Serve(service), small = await Serve(service, mostBody: 1000);
        using var client = new HttpClient();
        async Task Refused(int status, WebApplication server, string route, HttpContent form)
        {
            using HttpResponseMessage response = await client.PostAsync(server.Urls.First() + route, form);
            Assert.Equal(status, (int)response.StatusCode);
            Assert.Equal("The form could not be read: it is damaged, or its recording is larger than 64 MB.", Reason(await response.Content.ReadFromJsonAsync<JsonElement>()));
        }
        static ByteArrayContent Raw(string body, string type)
        {
            var content = new ByteArrayContent(Encoding.UTF8.GetBytes(body));
            content.Headers.TryAddWithoutValidation("Content-Type", type);
            return content;
        }
        foreach (string route in new[] { "/v1/audio/voices", "/api/voices" })
        {
            await Refused(400, app, route, Raw("--x\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nAnna", "multipart/form-data; boundary=x"));
            await Refused(400, app, route, Raw("Anna", "multipart/form-data"));
            await Refused(400, app, route, Form("audio_sample", new MemoryStream(new byte[(64 << 20) + 1]), "Anna", "true"));
            await Refused(413, small, route, Form("audio_sample", new MemoryStream(new byte[2000]), "Anna", "true"));
        }
    }

    /// <summary>How far two recordings of 16-bit samples are apart where they differ most.</summary>
    private static int Apart(byte[] one, byte[] other)
    {
        if (one.Length != other.Length) return int.MaxValue;
        ReadOnlySpan<short> a = MemoryMarshal.Cast<byte, short>(one), b = MemoryMarshal.Cast<byte, short>(other);
        int most = 0;
        for (int i = 0; i < a.Length; i++) most = Math.Max(most, Math.Abs(a[i] - b[i]));
        return most;
    }

    /// <summary>What the Web UI's page is told and does: the same in TensorSharp.Server.Host and TensorAgent.</summary>
    [Fact]
    public async Task TheWebUisVoices()
    {
        using ModelService service = Service(VoiceLibrary.InMemory());
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--model", files.Thinker, "--backend", "cpu", "--no-skills" }, _dir);
        var chat = new WebUiChatService(service, new SessionManager(), options, new UploadStoragePolicy(Path.Combine(_dir, "uploads")),
            new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() }), null, null, null, NullLoggerFactory.Instance);
        JsonElement Speech(object answer) => JsonSerializer.SerializeToElement(answer, new JsonSerializerOptions(JsonSerializerDefaults.Web)).GetProperty("speechOutput");
        JsonElement cloning = Speech(chat.GetModels()).GetProperty("cloning");
        Assert.Equal((3, 12, 0), (cloning.GetProperty("leastSeconds").GetDouble(), cloning.GetProperty("mostSeconds").GetDouble(), cloning.GetProperty("voices").GetArrayLength()));

        static WebUiUploadFile File(MemoryStream recording) => new("me.wav", recording.Length, () => recording);
        JsonElement made = Speech(await chat.AddVoiceAsync("My voice", "true", File(Recording(4)), CancellationToken.None));
        Assert.Equal(new[] { "chelsie", "My voice" }, made.GetProperty("voices").EnumerateArray().Select(v => v.GetString()));
        Assert.Equal("My voice", Assert.Single(made.GetProperty("cloning").GetProperty("voices").EnumerateArray()).GetString());
        foreach (Func<Task> refused in new Func<Task>[]
        {
            () => chat.AddVoiceAsync("my voice", "true", File(Recording(4)), CancellationToken.None),
            () => chat.AddVoiceAsync("Another", null, File(Recording(4)), CancellationToken.None),
            () => chat.AddVoiceAsync("Another", "true", null, CancellationToken.None),
        })
            Assert.Equal(400, (await Assert.ThrowsAsync<WebUiRequestRejectedException>(refused)).StatusCode);
        Assert.Equal(0, Speech(chat.RemoveVoice("My voice")).GetProperty("cloning").GetProperty("voices").GetArrayLength());
        Assert.Equal(404, Assert.Throws<WebUiRequestRejectedException>(() => chat.RemoveVoice("My voice")).StatusCode);
    }
}
