using TensorAgent.Core.Catalog;
using TensorAgent.Core.Hosting;
using TensorSharp.Models.Sophon;

namespace TensorAgent.Tests;

/// <summary>The Sophon-Realtime entry: a thinker and, in files of their own, the ear, the talker, its codec and the voices.</summary>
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

    /// <summary>The store keeps an entry's files in one folder; the engine is given the ear and looks for the rest there.</summary>
    [Fact]
    public void TheEngineFindsTheOtherPartsBesideTheEar()
    {
        CatalogModel model = ModelCatalog.Find("sophon-realtime-4b-flash-q8-0")!;
        string folder = Directory.CreateTempSubdirectory("tensoragent-sophon-").FullName;
        try
        {
            foreach (CatalogFile file in model.Files) File.WriteAllBytes(Path.Combine(folder, file.FileName), Array.Empty<byte>());
            SophonCompanion found = SophonCompanion.Locate(Path.Combine(folder, model.Projector!.FileName));
            Assert.Null(found.MissingForSpeech);
            Assert.Equal(new[] { "brand_en", "brand_zh", "chelsie_en", "chelsie_zh" }, found.Voices.Keys.Order(StringComparer.Ordinal));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
