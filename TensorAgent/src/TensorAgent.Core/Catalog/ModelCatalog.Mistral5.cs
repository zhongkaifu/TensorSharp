// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

namespace TensorAgent.Core.Catalog;

public static partial class ModelCatalog
{
    // Mistral 5 Nano Preview, NemoChonk 95B-A7B (general.architecture "nemochonk"): 40 layers, 32 gated delta products (a
    // fixed recurrent state, no K/V) and 8 sparse-attention layers with one KV head of 256 and an indexer key of 128, 512
    // routed experts (10 active) plus a shared one. The files are config/mistral-5-nano.json's: sizes and SHA-256 from the
    // tree API on 2026-12-28.
    private const string Mistral5Repo = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF";
    private const string Mistral5Commit = "230bd63684ec5070de38c6feecec8ce2767de429";
    private const string Mistral5DFlash2Repo = "tlwu/NemoChonk-Nano-95B-A7B-DFlash2";
    private const string Mistral5DFlash2Commit = "9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6";

    private static CatalogModel Mistral5Nano() => new()
    {
        Id = "mistral-5-nano-95b-a7b-iq2xxs",
        DisplayName = "Mistral 5 Nano 95B-A7B",
        Family = CatalogFamily.Mistral5,
        Kind = CatalogArchitectureKind.MixtureOfExperts,
        Parameters = "catalog.extended.95b7b.parameters",
        Quantization = "UD-IQ2_XXS",
        Files = new[]
        {
            new CatalogFile(CatalogFileRole.Weights, "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
                Hf(Mistral5Repo, Mistral5Commit, "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"),
                26_760_020_512, "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839"),
            new CatalogFile(CatalogFileRole.Projector, "mmproj-BF16.gguf",
                Hf(Mistral5Repo, Mistral5Commit, "mmproj-BF16.gguf"),
                3_375_479_264, "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b", Optional: true),
            // The drafter as its trainer publishes it: safetensors, which the engine reads with the config.json beside it.
            new CatalogFile(CatalogFileRole.Draft, "NemoChonk-Nano-95B-A7B-DFlash2.safetensors",
                Hf(Mistral5DFlash2Repo, Mistral5DFlash2Commit, "model.safetensors"),
                1_119_685_744, "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53", Optional: true),
            new CatalogFile(CatalogFileRole.Draft, "config.json",
                Hf(Mistral5DFlash2Repo, Mistral5DFlash2Commit, "config.json"),
                1_234, "4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3", Optional: true),
        },
        Modalities = CatalogModalities.Image,
        MinDeviceMemoryGB = 48,
        // Only the eight attention layers grow with the context: 8 x (2 x 256 + 128) x 2 bytes a token at f16.
        ContextLength = 32768,
        DeclaredContextLength = 1_048_576,
        KvBytesPerToken = 8 * (2 * 256 + 128) * 2,
        // f16 whatever the app's setting says: the family keeps no block-quantized cache, and this one is small.
        KvCacheDtype = "f16",
        KeepsKvCacheDtype = true,
        LeanCaches = true,
        // The model card's settings (also general.sampling in the GGUF); it names no top-k and no repetition penalty.
        Sampling = new CatalogSampling(1.0f, 0, 1.0f, 0.005f) { RepetitionPenalty = 1.0f },
        // No DraftTuning: the engine picks each window from step costs it measures once on the device.
        SupportsThinking = true,
        License = "Mistral 5 Ecosystem Open-Weight License",
        Notes = "catalog.model.mistral5Size95bA7b.notes",
    };
}
