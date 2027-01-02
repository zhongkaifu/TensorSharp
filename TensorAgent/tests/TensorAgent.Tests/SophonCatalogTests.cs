using TensorAgent.Core.Catalog;
using TensorAgent.Core.Hosting;
using TensorSharp.Models.Sophon;

namespace TensorAgent.Tests;

/// <summary>The Sophon-Realtime entries: a thinker and, in files of their own, the ear, the talker, its codec and, by release, the voices or the
/// picture encoder and the talker's vocabulary.</summary>
public sealed class SophonCatalogTests
{
    private const string Release = "https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash/resolve/052cb79374c1e91450a223f43f33da030a06f9e4/";
    private const string MlxRelease = "https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX/resolve/42cf281bbb5f5a0869912d64a19771a0e5278394/";
    private const string Gguf = "https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF/resolve/baf989385031c4fb4d0d7abb0a74465447cd56d7/";

    [Fact]
    public void TheEntryIsAThinkerWithItsEarTalkerCodecAndVoices()
    {
        CatalogModel model = ModelCatalog.Find("sophon-realtime-4b-flash-q8-0")!;
        Assert.Equal(CatalogFamily.SophonRealtime, model.Family);
        Assert.Equal((Gguf + "Sophon-Realtime-4B-Flash-Q8_0.gguf", 4_280_405_184, "8c15a36888350f5a610a0c8425923188bac398a3707eb1dcb4968c96805c78d4"),
            (model.Weights.Url, model.Weights.Bytes, model.Weights.Sha256));
        Assert.Equal((24, 20_480), (model.MinDeviceMemoryGB, model.DesktopContextLength));
        Assert.Equal(new[] { Release + "talker/model.safetensors", Release + "talker/speech_tokenizer/model.safetensors" },
            model.Files.Where(f => f.Role == CatalogFileRole.SpeechDecoder).Select(f => f.Url));
        Assert.Equal(MlxRelease + "ear/ear.safetensors", model.Projector!.Url);
        CatalogFile[] voices = model.Files.Where(f => f.Role == CatalogFileRole.Voice).ToArray();
        Assert.Equal(4, voices.Length);
        Assert.All(voices, f => Assert.Equal(MlxRelease + "voices/" + f.FileName, f.Url));
        // Everything that a spoken conversation needs is fetched with the model.
        Assert.DoesNotContain(model.Files, f => f.Optional);
        Assert.Equal(CatalogModalities.Audio, model.Modalities);
        Assert.False(model.SupportsThinking);
        // The project's own serving values: a repetition penalty would be the engine's 1.1 if none were stated.
        var sampling = AgentAppHost.SamplingDefaultsFor(model).Values;
        Assert.Equal((0.7f, 0, 0.9f, 1.0f), (sampling.Temperature, sampling.TopK, sampling.TopP, sampling.RepetitionPenalty));
        Assert.Equal(40_960, EngineMemoryPolicy.DefaultContextLength(model, DeviceClass.Desktop));
    }

    [Fact]
    public void V2IsAThinkerWithItsEarPictureEncoderTalkerCodecAndVocabulary()
    {
        const string repository = "https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B/resolve/15ec51a36e4dc9292c9c81df40198e2ed92f8e7c/";
        const string release = repository + "talker/";
        CatalogModel model = ModelCatalog.Find("sophon-realtime-v2-29b-q4km")!;
        Assert.Equal(CatalogFamily.SophonRealtime, model.Family);
        Assert.Equal(("https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF/resolve/50c2990c9c7342ebeff340d50aa7dc8647f5d6f2/DuplexJev-27B-Q4_K_M.gguf",
                16_742_037_536, "f1baaeed171fcb7a1b1d9333254e48c92c7cfc993958e73e554780db78d2e3fc"),
            (model.Weights.Url, model.Weights.Bytes, model.Weights.Sha256));
        Assert.Equal("https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX/resolve/95dd319b7e2b77eb73decc7ffb736babdf5fdbe0/ear/ear.safetensors", model.Projector!.Url);
        CatalogFile pictures = model.Files.Single(f => f.Role == CatalogFileRole.VisionProjector);
        Assert.Equal((repository + "vision/visual.safetensors", 921_497_224, "d7defc90994f7bbc58a8feb8d3c4144895babb434a9be9f47e88ae3646e1df33"),
            (pictures.Url, pictures.Bytes, pictures.Sha256));
        Assert.Equal(new[] { release + "model.safetensors", release + "speech_tokenizer/model.safetensors", release + "vocab.json", release + "merges.txt" },
            model.Files.Where(f => f.Role == CatalogFileRole.SpeechDecoder).Select(f => f.Url));
        // The codec is the 4B's, byte for byte.
        Assert.Equal(ModelCatalog.Find("sophon-realtime-4b-flash-q8-0")!.Files.Single(f => f.FileName == "speech_tokenizer.safetensors").Sha256,
            model.Files.Single(f => f.FileName == "speech_tokenizer.safetensors").Sha256);
        Assert.DoesNotContain(model.Files, f => f.Optional || f.Role == CatalogFileRole.Voice);
        Assert.Equal(22_987_408_578, model.TotalBytes);
        Assert.Equal(CatalogModalities.Image | CatalogModalities.Audio, model.Modalities);
        Assert.True(model.SupportsThinking);
        // An agent that somebody waits for on the phone thinks no longer before a step than the server's (config/sophon-realtime-v2-29b-q4.json).
        Assert.Contains($"\"TS_THINKING_BUDGET\": \"{model.ThinkingLimit}\"", ServerConfiguration("sophon-realtime-v2-29b-q4.json"), StringComparison.Ordinal);
        Assert.Equal(262_144, EngineMemoryPolicy.DefaultContextLength(model, DeviceClass.Desktop));
    }

    private static string ServerConfiguration(string name)
    {
        DirectoryInfo? folder = new(AppContext.BaseDirectory);
        while (folder != null && !File.Exists(Path.Combine(folder.FullName, "config", name))) folder = folder.Parent;
        Assert.NotNull(folder);
        return File.ReadAllText(Path.Combine(folder.FullName, "config", name));
    }

    /// <summary>The store keeps an entry's files in one folder; the engine is given the ear and looks for the rest there.</summary>
    [Theory]
    [InlineData("sophon-realtime-4b-flash-q8-0", "brand_en brand_zh chelsie_en chelsie_zh")]
    [InlineData("sophon-realtime-v2-29b-q4km", "")]
    public void TheEngineFindsTheOtherPartsBesideTheEar(string id, string voices)
    {
        CatalogModel model = ModelCatalog.Find(id)!;
        string folder = Directory.CreateTempSubdirectory("tensoragent-sophon-").FullName;
        try
        {
            foreach (CatalogFile file in model.Files) File.WriteAllBytes(Path.Combine(folder, file.FileName), Array.Empty<byte>());
            SophonCompanion found = SophonCompanion.Locate(Path.Combine(folder, model.Projector!.FileName));
            Assert.Null(found.MissingForSpeech(voices.Length > 0 ? SophonRelease.Flash : SophonRelease.V2));
            Assert.Equal(voices, string.Join(' ', found.Voices.Keys.Order(StringComparer.Ordinal)));
            // The 4B has no picture encoder.
            Assert.Equal(model.Files.SingleOrDefault(f => f.Role == CatalogFileRole.VisionProjector)?.FileName, Path.GetFileName(found.PicturesPath));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
