// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

namespace TensorAgent.Core.Catalog;

public static partial class ModelCatalog
{
    // Sophon-Realtime-4B-Flash: a Qwen3-4B thinker that hears through its own encoder (the "ear") and speaks through a
    // Qwen3-TTS talker and codec. The files are config/sophon-realtime-4b-flash.json's, read on 2026-12-28: the thinker's
    // GGUF is Xylolabs' conversion, the ear and the voices are the ones the project publishes with its MLX build, and the
    // talker and the codec are the original release's. Sizes and SHA-256 are the LFS objects at the pinned commits, checked
    // against the downloaded bytes the same day.
    //
    // One entry, at Q8_0: over 80 recorded conversations it chose the original weights' word 99% of the time, the Q4_K_M 93%
    // (docs/models/sophon-realtime.md). The smaller file would not open a smaller tier: an app's conversation costs this
    // decoder 147 KB a token whatever its weights are. config/sophon-realtime-4b-flash-q4.json has it for the hosts.
    //
    // The engine finds the talker, the codec and the voices beside the ear by these names (SophonCompanion): the store keeps
    // an entry's files in one folder, so the published tree's names (talker/model.safetensors, ...) become flat ones.
    private const string SophonGgufCommit = "baf989385031c4fb4d0d7abb0a74465447cd56d7";
    private const string SophonMlxCommit = "42cf281bbb5f5a0869912d64a19771a0e5278394";
    private const string SophonCommit = "052cb79374c1e91450a223f43f33da030a06f9e4";

    private static CatalogFile SophonVoice(string name, string sha256) => new(CatalogFileRole.Voice, name,
        Hf("adventists-ai/Sophon-Realtime-4B-Flash-MLX", SophonMlxCommit, "voices/" + name), 8_320, sha256);

    private static CatalogModel SophonRealtime() => new()
    {
        Id = "sophon-realtime-4b-flash-q8-0",
        DisplayName = "Sophon-Realtime 4B Flash",
        Family = CatalogFamily.SophonRealtime,
        Kind = CatalogArchitectureKind.Dense,
        Parameters = "4B",
        Quantization = "Q8_0",
        Files = new[]
        {
            new CatalogFile(CatalogFileRole.Weights, "Sophon-Realtime-4B-Flash-Q8_0.gguf",
                Hf("Xylolabs/Sophon-Realtime-4B-Flash-GGUF", SophonGgufCommit, "Sophon-Realtime-4B-Flash-Q8_0.gguf"),
                4_280_405_184, "8c15a36888350f5a610a0c8425923188bac398a3707eb1dcb4968c96805c78d4"),
            new CatalogFile(CatalogFileRole.Projector, "ear.safetensors",
                Hf("adventists-ai/Sophon-Realtime-4B-Flash-MLX", SophonMlxCommit, "ear/ear.safetensors"),
                394_515_320, "c2a5a1ce68a1c3bf0b127f3db88ac0c1d05948cb416589a5219de5207d0fd942"),
            // Required, as the ear is: a spoken conversation is what the entry is for.
            new CatalogFile(CatalogFileRole.SpeechDecoder, "talker.safetensors",
                Hf("adventists-ai/Sophon-Realtime-4B-Flash", SophonCommit, "talker/model.safetensors"),
                3_857_413_744, "4058a6b5f8a133bb60626b183c836c84a9ed0f9267abfe74639a97b553c8b836"),
            new CatalogFile(CatalogFileRole.SpeechDecoder, "speech_tokenizer.safetensors",
                Hf("adventists-ai/Sophon-Realtime-4B-Flash", SophonCommit, "talker/speech_tokenizer/model.safetensors"),
                682_293_092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
            SophonVoice("chelsie_zh.npy", "e4cb30246e4197baf3cec9405aa9a040b05e6897784d4e9a71b78fff77eed362"),
            SophonVoice("chelsie_en.npy", "e05a907b2c51564caa85a44c77fe90abd71512d8bc4b60a449d36e5d42278169"),
            SophonVoice("brand_zh.npy", "44adf5d14f44815330e5f9d85f554ff01473ddd8a2490d9892f8c0f30bdf86fe"),
            SophonVoice("brand_en.npy", "3371839f5cc76f59a313eb2af8de14513e52b0df1fa3e59789c5bd16a016a946"),
        },
        // Input only, as for LFM3-Omni: AudioOutput means a video generator whose clips have sound.
        Modalities = CatalogModalities.Audio,
        // Beside the thinker, the ear, the talker (1.4 GB: it is requantized to Q8_0 as it is loaded) and the codec stay
        // resident, about 2.5 GB. Desktop window 20,480.
        MinDeviceMemoryGB = 24,
        ContextLength = 16384,
        DeclaredContextLength = 40_960,
        // 36 layers of eight KV heads of 128.
        KvBytesPerToken = 36 * 8 * 128 * 2 * 2,
        KvCacheDtype = "f16",
        LeanCaches = true,
        // What the project serves its thinker with (its deployment's default_sampling_params): no top-k and no penalty.
        Sampling = new CatalogSampling(0.7f, 0, 0.9f, 0.0f) { RepetitionPenalty = 1.0f },
        SupportsThinking = false,
        Experimental = true,
        License = ApacheLicense,
        Notes = "catalog.sophonRealtime.notes",
    };
}
