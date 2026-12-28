// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

namespace TensorAgent.Core.Catalog;

public static partial class ModelCatalog
{
    // Qwen4-35B-A3B (general.architecture "qwen4exp"): 40 layers, 30 Gated DeltaNet (a fixed recurrent state, no K/V)
    // and 10 sparse-attention layers with two KV heads of 256, 256 routed experts (8 active) plus a shared one, a
    // built-in MTP head (blk.40) and a per-layer-input n-gram table. Read on 2026-12-04 from the pinned GGUF's metadata.
    // The files are config/qwen4-35b-a3b.json's, sizes and SHA-256 from the tree API. unsloth/Qwen4-35B-A3B-GGUF
    // 3260a77d is the release of 2026-12-09: it retrained the MTP head alone, which the app does not draft with, so
    // the shard an earlier build installed (same name, same size) is as good and nothing asks for it again.
    private const string Qwen4Commit = "3260a77d6f04ad2a5b227b1915b6a1d148140fad";
    private const string Qwen4DFlash2Commit = "7be07e1b0043b6de7365249638ff8444041f6c9c";

    // Shard 2 of every Qwen4 GGUF is the n-gram table alone (per_layer_token_embd, 160 M rows of 128). The engine
    // gathers a token's rows on the host from the file mapping and never binds the table on the GPU
    // (Qwen4ExpRuntimeModel.IsHostOnlyWeight), and nothing warms it, so it is read from the SSD on demand.
    private const long Qwen4NgramTableBytes = 11_520_258_240;

    private static CatalogModel Qwen4Moe() => new()
    {
        Id = "qwen4-35b-a3b-q4kxl",
        DisplayName = "Qwen4 35B-A3B",
        Family = CatalogFamily.Qwen4,
        Kind = CatalogArchitectureKind.MixtureOfExperts,
        Parameters = "catalog.extended.35b3b.parameters",
        Quantization = "UD-Q4_K_XL",
        // Two gguf-split shards in the repository's UD-Q4_K_XL folder: the trunk with the experts, then the n-gram
        // table. The engine is pointed at the first and opens the second beside it by name.
        Files = new[]
        {
            new CatalogFile(CatalogFileRole.Weights, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                Hf("unsloth/Qwen4-35B-A3B-GGUF", Qwen4Commit, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
                24_719_106_144, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")
            {
                // The first upload differs in the MTP layer alone, and an installed one serves: same name, same size.
                Earlier = new[] { new CatalogEarlierRelease("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24_719_106_144) },
            },
            new CatalogFile(CatalogFileRole.WeightsShard, "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                Hf("unsloth/Qwen4-35B-A3B-GGUF", Qwen4Commit, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
                Qwen4NgramTableBytes, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
            new CatalogFile(CatalogFileRole.Projector, "mmproj-F16.gguf",
                Hf("unsloth/Qwen4-35B-A3B-GGUF", Qwen4Commit, "mmproj-F16.gguf"),
                899_283_200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6", Optional: true),
            // incoai's fine-tune of the DFlash2 drafter for agent and chat text: 7% faster on 218 agent turns than
            // the RadixArk drafter earlier builds installed, which still works.
            new CatalogFile(CatalogFileRole.Draft, "Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
                Hf("maternion/Qwen4-35B-A3B-DFlash2-GGUF", Qwen4DFlash2Commit, "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"),
                431_126_016, "17c84eccc8a932aa29a80d9b7458d47d186b2ce22a796a35155a4701a9ad0d62", Optional: true)
            {
                Earlier = new[] { new CatalogEarlierRelease("dflash2-Qwen4-35B-A3B-Q8_0.gguf", 431_124_512) },
            },
        },
        Modalities = CatalogModalities.Image,
        // 48: the trunk's 24.7 GB stay resident beside the app and macOS, and the n-gram table is read from the SSD.
        // MEASURED in the Debug Mac app on 2026-12-04 (M5 Pro 48 GB, ggml_metal, a q4_0 cache,
        // LeanCaches), chat-e2e.py's seven scenarios with the projector: all passed, phys_footprint_peak 5.5 GB, so
        // 24.7 + 5.5 + 5 GB for macOS is about 35 GB: past a 32 GB Mac, inside a 48 GB one. Loading prefaulted only the
        // trunk (23.0 GiB); a new chat reused 99.5-99.7% of the 7.0k-token shared prompt (first token 0.26-0.30 s).
        MinDeviceMemoryGB = 48,
        WeightsPagedFromDiskBytes = Qwen4NgramTableBytes,
        // Only the ten sparse-attention layers grow with the context: 10 x 2 x 256 x 2 x 2 bytes a token at f16.
        ContextLength = 32768,
        DeclaredContextLength = 1_048_576,
        KvBytesPerToken = 10 * 2 * 256 * 2 * 2,
        // f16 whatever the app's setting says. The runtime reads block-quantized K/V in every qwen4exp layer too, but
        // the Metal kernels for a decode step's sparse attention take f16 alone. MEASURED with the app's settings on an
        // M5 Pro (2026-12-26, twelve texts, twice each): q8_0 decoded them 3 to 11% slower, to save 0.3 GB in a full
        // 32K window beside 24.7 GB of weights.
        KvCacheDtype = "f16",
        KeepsKvCacheDtype = true,
        LeanCaches = true,
        // The model card's non-thinking settings (the app starts with thinking off), and its repetition penalty of
        // 1.0 in both modes, where the engine's default is 1.1.
        Sampling = new CatalogSampling(0.7f, 20, 0.8f, 0.0f) { RepetitionPenalty = 1.0f },
        // No DraftTuning: with the DFlash2 companion the engine picks each window, up to the drafter's seven tokens,
        // from step costs it measures once on the device, and proposes from the prompt where that is worth more. A fixed
        // gate turns both off: the four tokens at 0.35 earlier builds set decoded an edit at half the speed.
        SupportsThinking = true,
        License = ApacheLicense,
        Notes = "catalog.model.qwen4Size35bA3b.notes",
    };
}
