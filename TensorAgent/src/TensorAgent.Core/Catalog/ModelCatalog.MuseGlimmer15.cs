// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

namespace TensorAgent.Core.Catalog;

public static partial class ModelCatalog
{
    // Muse-Glimmer 1.5 30B (general.architecture "muse-glimmer"): the 1.0 network trained again, with INT4 weights in
    // groups of 256 stored losslessly as Q4_K. 52 layers with two KV heads of 128, of which 13 attend the whole context
    // and 39 a window of 2,048 tokens. The files are config/muse-glimmer-1.5-30b.json's: sizes and SHA-256 are the LFS
    // objects at meta-models/Muse-Glimmer-1.5-30B-GGUF 916bf4e6, the repository's head on 2026-12-21.
    private const string MuseGlimmer15Repo = "meta-models/Muse-Glimmer-1.5-30B-GGUF";
    private const string MuseGlimmer15Commit = "916bf4e6737f6e99751310a7d4c569f21da516aa";

    private static CatalogModel MuseGlimmer15() => new()
    {
        Id = "muse-glimmer-1.5-30b-q4k",
        DisplayName = "Muse-Glimmer 1.5 30B",
        Family = CatalogFamily.MuseGlimmer,
        Kind = CatalogArchitectureKind.Dense,
        Parameters = "30B",
        Quantization = "INT4 (Q4_K)",
        Files = new[]
        {
            new CatalogFile(CatalogFileRole.Weights, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                Hf(MuseGlimmer15Repo, MuseGlimmer15Commit, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
                15_686_273_440, "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
            new CatalogFile(CatalogFileRole.Projector, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
                Hf(MuseGlimmer15Repo, MuseGlimmer15Commit, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"),
                1_664_293_760, "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827", Optional: true),
            new CatalogFile(CatalogFileRole.Draft, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                Hf(MuseGlimmer15Repo, MuseGlimmer15Commit, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
                1_883_980_192, "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2", Optional: true),
        },
        Modalities = CatalogModalities.Image | CatalogModalities.Video,
        // MEASURED in the Mac app on 2026-12-21 (M5 Pro 48 GB, ggml_metal, a desktop's default q8_0 cache, LeanCaches),
        // chat-e2e.py's seven scenarios with the projector and the drafter, all passed on both routes. Macs before M5
        // read the mapped weights through ggml's Q4_K products (TS_GROUPED_INT4=0 here): 15.7 GB of file beside a
        // footprint of 6.0 GB at its highest. An M5 copies the weights packed for its int8 products, so they are in the
        // footprint, 21 GB at its highest, and the file is not read again. Either way about 27 GB with macOS.
        MinDeviceMemoryGB = 32,
        ContextLength = 32768,
        DeclaredContextLength = 1_048_576,
        // Only the 13 full-attention layers grow with the context: 13 x 2 x 128 x 2 x 2 bytes a token at f16.
        KvBytesPerToken = 13 * 2 * 128 * 2 * 2,
        // f16: TensorSharp's Metal attention for grouped heads reads f16 K/V, and the cache is small at any precision.
        // The app's own setting wins over it (q8_0 on a new desktop install), which the measurements above ran with.
        KvCacheDtype = "f16",
        LeanCaches = true,
        // general.sampling.* in the GGUF, which states no repetition penalty: 1.0, where the engine's default is 1.1.
        Sampling = new CatalogSampling(1.0f, 64, 0.95f, 0.0f) { RepetitionPenalty = 1.0f },
        // No DraftTuning: the drafter's window (15) and gate are the engine's own for this architecture. The Release Mac
        // app's benchmark, 7k-token prompts, drafted against plain: prose 19.9 against 17.7 tok/s, a file quoted back 127
        // against 17.9.
        SupportsThinking = true,
        License = ApacheLicense,
        Notes = "catalog.model.museGlimmer15Size30b.notes",
    };
}
