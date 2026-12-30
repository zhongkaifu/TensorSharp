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

namespace TensorAgent.Core.Catalog;

/// <summary>
/// The built-in model list. Downloadable entries' sizes and hashes were read from the
/// Hugging Face tree API (LFS object ids) on 2026-09-01 (Bonsai 2 27B on 2026-09-28;
/// Muse-Glimmer 30B and Qwen-Image 2.1 on 2026-09-30, Qwen3.8 27B on 2026-11-05; MiniMax-H3 on
/// 2026-09-30 from bare clones of unsloth/MiniMax-H3-GGUF at d629413c and
/// MiniMaxAI/MiniMax-H3 at 42ed227e, their current heads, whose three tokenizer files are
/// plain git blobs hashed from their bytes),
/// so a download is verified against the exact bytes the publisher uploaded. A
/// sideload-only entry would carry the same immutable size/hash identity but
/// deliberately no URL, for a GGUF that embeds no publisher repository; the app then
/// verifies a user-selected local file instead. No built-in entry needs that today.
///
/// <para>
/// Sizing rule (why these quantizations): on GGML Metal the quantized weights are wrapped
/// as MTLBuffers straight over the GGUF mmap, and Metal keeps those pages resident, so
/// the resident set is about the file size plus the KV cache, the projector (materialised
/// as F32, so roughly twice its file size) and ~0.5 GB of compute buffers. An iPhone with
/// 12 GB grants an app with the increased-memory entitlement roughly 8.5 GB, which is why
/// the 12 GB tier tops out around 7.5 GB of weights and everything larger is offered only
/// to 16 GB iPads.
/// </para>
/// <para>
/// Qwen3.8 Flash Next's Q2_K_XL and IQ1_M shards were read on 2026-12-27 at
/// unsloth/Qwen3.8-Flash-Next-GGUF main = f5d175de, the configs' revision. Its projector and shared MTP head have not
/// changed since 2026-10-03.
/// </para>
/// <para>
/// The 24 and 32 GB tiers are desktop tiers, including Windows and macOS. Their dense
/// entries are the models a phone can only run as one- or two-bit
/// quantizations that cost real quality, so they are offered at three or four bits where
/// the memory exists rather than squeezed onto a phone. A Mac has no jetsam, so the tier is
/// what the weights (which a dense model reads in full for every token) plus the app's
/// measured footprint plus macOS need; below that every token pages the model in from
/// disk. The large chat entries also keep the phone's cache budget
/// (<see cref="CatalogModel.LeanCaches"/>), without which the engine's desktop defaults
/// alone grew the app to 18.8 GB beside Qwen3.8 27B's UD-Q4_K_XL weights.
/// </para>
/// <para>
/// Qwen3.8 Flash Next's file is larger than its tier's RAM, on purpose: the Q2_K_XL entry
/// is offered from 48 GB and the IQ1_M entry from 32 GB (validated on Windows CUDA with
/// 16 GB VRAM). The engine reads its n-gram table and most of its experts from the SSD on demand
/// (<see cref="CatalogModel.WeightsPagedFromDiskBytes"/>). Resident weights, active caches,
/// compute buffers and headroom for paging determine RAM needs, separately from storage size.
/// </para>
/// </summary>
public static partial class ModelCatalog
{
    private const string GemmaLicense = "catalog.license.gemma";
    private const string ApacheLicense = "Apache-2.0";
    // The denoisers' license. Its "Applicable Territory" excludes the EU, the UK, the
    // Republic of Korea and the US, which the entries' notes say; the Qwen3-VL text
    // encoder is Apache-2.0.
    private const string MiniMaxH3License = "catalog.license.minimaxH3";
    // Qwen-Image 2.1's own license (Qwen/Qwen-Image-2.1, and the GGUF and VAE repackagings
    // of it): research and evaluation only. Its Qwen3-VL text encoder is Apache-2.0.
    private const string QwenImageLicense = "catalog.license.qwenImage";
    // MiniMax-H3-Image's own license (its Comfy-Org and Unsloth repackagings carry the same text), which the
    // entries declare as terms to accept before their first download (CatalogLicenseTerms): the user decided on
    // 2026-11-19 to list the model with its terms shown and accepted at download (decision D9).
    private const string MiniMaxH3ImageLicense = "catalog.license.minimaxH3Image";

    // A download pinned to a commit whose file has the entry's size and sha256, never to a branch: a publisher can
    // replace a file under the same name, and then no fresh install can match the hash. ggml-org re-uploaded its
    // Gemma 4 E2B and E4B files on 2026-11-08 and 2026-11-12, and main stopped serving the bytes these entries
    // verify. CatalogTests.EveryDownloadIsPinnedToACommit holds every URL of both catalogs to this.
    private static string Hf(string repo, string commit, string file) => $"https://huggingface.co/{repo}/resolve/{commit}/{file}";

    // Unsloth's Flash Next files for the three Flash Next entries, at the revision config/qwen3.8-flash-next*.json
    // download them from: the upload of 2026-11-13. Earlier builds installed the one before it (766911a6), which the
    // entries still accept as a whole (CatalogModel.EarlierWeights).
    private const string FlashNextCommit = "f5d175de2cf7f720d45d6064019a81fcf056e986";
    private const string Gemma4E2bCommit = "2a8538c2e2d4687953a86c422c7c623cfd022880";

    public static IReadOnlyList<CatalogModel> BuiltIn { get; } = new[]
    {
        new CatalogModel
        {
            Id = "gemma-4-e2b-q8",
            DisplayName = "Gemma 4 E2B",
            Family = CatalogFamily.Gemma4,
            Kind = CatalogArchitectureKind.Dense,
            Parameters = "catalog.model.gemma4E2b.parameters",
            Quantization = "Q8_0",
            // ggml-org's upload of 2026-11-12. Against its upload of 2026-10-19, which earlier builds installed, the
            // weights carry Google's tokenizer correction (267 merges of 233 unused tokens gone) and the projector one
            // more metadata key; the sampled tensors are equal, so an installed copy keeps serving.
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "gemma-4-E2B-it-Q8_0.gguf",
                    Hf("ggml-org/gemma-4-E2B-it-GGUF", Gemma4E2bCommit, "gemma-4-E2B-it-Q8_0.gguf"),
                    4_967_491_520, "c36d5e6be0d91124d8b995f5ad4e1ab0d307f6d95cdd08308820350dbd96ad15")
                {
                    Earlier = new[] { new CatalogEarlierRelease("gemma-4-E2B-it-Q8_0.gguf", 4_967_497_152) },
                },
                new CatalogFile(CatalogFileRole.Projector, "mmproj-gemma-4-E2B-it-Q8_0.gguf",
                    Hf("ggml-org/gemma-4-E2B-it-GGUF", Gemma4E2bCommit, "mmproj-gemma-4-E2B-it-Q8_0.gguf"),
                    557_368_096, "042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429")
                {
                    Earlier = new[] { new CatalogEarlierRelease("mmproj-gemma-4-E2B-it-Q8_0.gguf", 557_368_064) },
                },
                new CatalogFile(CatalogFileRole.Draft, "mtp-gemma-4-E2B-it-Q8_0.gguf",
                    Hf("ggml-org/gemma-4-E2B-it-GGUF", Gemma4E2bCommit, "mtp-gemma-4-E2B-it-Q8_0.gguf"),
                    97_817_696, "c4fba8d43b40c9fab8c3db15ca6ef00fd28192208753f1f038269c176437068a", Optional: true),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Audio | CatalogModalities.Video,
            MinDeviceMemoryGB = 12,
            ContextLength = 8192,
            DeclaredContextLength = 131_072,
            // 35 layers, one in five global (head_dim 512, one KV head), and the last 20
            // share the K/V of earlier layers (shared_kv_layers), so three global layers
            // own a cache: 3 x 1 x 512 x 2 x 2 bytes. The sliding layers' 512-row rings
            // are a fixed 6 MiB. Desktop window 32,768.
            KvBytesPerToken = 3 * 1 * 512 * 2 * 2,
            // f16 whatever the setting says, in every Gemma 4 entry: the shared runtime reads a quantized cache too, but
            // the E4B's Q8_0 decoded 5% slower with q8_0 and 7% slower with q4_0 (M5 Pro, 49.4 / 46.9 / 45.8 tok/s), to
            // save at most 0.1 GB in the phone's 8K window.
            KvCacheDtype = "f16",
            KeepsKvCacheDtype = true,
            Sampling = new CatalogSampling(1.0f, 64, 0.95f, 0.0f),
            SupportsThinking = true,
            License = GemmaLicense,
            Notes = "catalog.model.gemma4E2b.notes",
        },
        new CatalogModel
        {
            Id = "gemma-4-e4b-iq4xs",
            DisplayName = "Gemma 4 E4B",
            Family = CatalogFamily.Gemma4,
            Kind = CatalogArchitectureKind.Dense,
            Parameters = "catalog.model.gemma4E4b.parameters",
            Quantization = "IQ4_XS",
            // Unsloth's weights at the revision the shipped configs read that repository at (its head); ggml-org's
            // projector and MTP head at its upload of 2026-10-19 (a69f018d), whose 2026-11-08 and 2026-11-12 uploads
            // changed the projector.
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "gemma-4-E4B-it-IQ4_XS.gguf",
                    Hf("unsloth/gemma-4-E4B-it-GGUF", "bfc15c382204943c3a8fff0c750b94ae2364d7a3", "gemma-4-E4B-it-IQ4_XS.gguf"),
                    4_715_416_704, "0847f7300471e9a61abaeb46b45b3d61e393af8fa6d6aa70c563623773670dd9"),
                new CatalogFile(CatalogFileRole.Projector, "mmproj-gemma-4-E4B-it-Q8_0.gguf",
                    Hf("ggml-org/gemma-4-E4B-it-GGUF", "a69f018d7678a2b9f5e705f8903d6fb29b9b25dc", "mmproj-gemma-4-E4B-it-Q8_0.gguf"),
                    559_874_816, "197f49a93027f9843772bd24a6a9e0be2a32a788de5a3def330e9c585d86edd1"),
                new CatalogFile(CatalogFileRole.Draft, "mtp-gemma-4-E4B-it-Q8_0.gguf",
                    Hf("ggml-org/gemma-4-E4B-it-GGUF", "a69f018d7678a2b9f5e705f8903d6fb29b9b25dc", "mtp-gemma-4-E4B-it-Q8_0.gguf"),
                    98_653_280, "f38ae62962657c7a6303c49bbb147e9ae23634e911cfa532fac0818c2e18b665", Optional: true),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Audio | CatalogModalities.Video,
            MinDeviceMemoryGB = 12,
            ContextLength = 8192,
            DeclaredContextLength = 131_072,
            // 42 layers, one in six global (two KV heads of 512), the last 18 sharing earlier
            // layers' K/V: four global layers own a cache, 4 x 2 x 512 x 2 x 2 bytes (the
            // 148 MiB the engine reports at 8K is this plus the fixed 20 MiB of 512-row
            // sliding rings). On the 12 GB tier that affords a 16,384 desktop window.
            KvBytesPerToken = 4 * 2 * 512 * 2 * 2,
            KvCacheDtype = "f16",
            KeepsKvCacheDtype = true,
            Sampling = new CatalogSampling(1.0f, 64, 0.95f, 0.0f),
            SupportsThinking = true,
            License = GemmaLicense,
            Notes = "catalog.model.gemma4E4b.notes",
        },
        new CatalogModel
        {
            Id = "bonsai-2-27b-ptq1-0",
            DisplayName = "Bonsai 2 27B",
            Family = CatalogFamily.Bonsai,
            Kind = CatalogArchitectureKind.Dense,
            Parameters = "27B",
            Quantization = "PTQ1_0",
            Files = new[]
            {
                // qwen35 hybrid (48 Gated DeltaNet + 16 full-attention layers) with ternary
                // g128 weights in PRISM's rotated basis. Sizes and LFS ids were read from
                // the tree API on 2026-09-28 (revision b072e1d3b35a0a630cece372c2127528e0994386).
                // PTQ1_0 and PQ2_0 hold the same trits, and the loader repacks either one
                // losslessly to GGML Q2_0, so the dense PTQ1_0 packing is simply the
                // smaller download (5.95 GB against 7.21 GB) for the same resident model.
                new CatalogFile(CatalogFileRole.Weights, "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
                    Hf("prism-ml/Ternary-Bonsai-2-27B-gguf", "b072e1d3b35a0a630cece372c2127528e0994386", "Ternary-Bonsai-2-27B-PTQ1_0.gguf"),
                    5_946_648_928, "53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3"),
                new CatalogFile(CatalogFileRole.Projector, "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
                    Hf("prism-ml/Ternary-Bonsai-2-27B-gguf", "b072e1d3b35a0a630cece372c2127528e0994386", "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"),
                    629_246_976, "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903", Optional: true),
            },
            Modalities = CatalogModalities.Image,
            // 16, not 12: unlike the entries above, these weights are not served from the
            // GGUF mapping. The Q2_0 repack lives in anonymous memory, ~7.7 GB for this
            // file (PTQ1_0 grows by about 29%), which with the KV cache and compute
            // buffers is more than the ~8.5 GB a 12 GB iPhone grants the app.
            MinDeviceMemoryGB = 16,
            ContextLength = 32768,
            DeclaredContextLength = 262_144,
            KvCacheDtype = "q8_0",
            // The publisher's thinking-mode recommendation (the GGUF does not carry min_p).
            Sampling = new CatalogSampling(1.0f, 20, 0.95f, 0.05f),
            SupportsThinking = true,
            // Bonsai2 is validated on desktop Metal/CPU, not yet on an iPad.
            Experimental = true,
            License = ApacheLicense,
            Notes = "catalog.model.bonsai2Size27b.notes",
        },
        new CatalogModel
        {
            Id = "qwen3.5-9b-iq4xs",
            DisplayName = "Qwen3.5 9B",
            Family = CatalogFamily.Qwen35,
            Kind = CatalogArchitectureKind.Dense,
            Parameters = "9B",
            Quantization = "IQ4_XS",
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "Qwen3.5-9B-IQ4_XS.gguf",
                    Hf("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Qwen3.5-9B-IQ4_XS.gguf"),
                    5_168_653_536, "7e918aeca06c52bcb528ea6b04b4ec957e75ee8c0a73138854c0dfcf371ea429"),
                new CatalogFile(CatalogFileRole.Projector, "mmproj-F16.gguf",
                    Hf("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "mmproj-F16.gguf"),
                    918_166_080, "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f", Optional: true),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Video,
            MinDeviceMemoryGB = 12,
            // 32768, not 8192: the reply-length setting is bounded by the CONTEXT
            // (ChatGenerationPipeline.ClampGenerationReserve trims the generation
            // reserve to what the window leaves after the prompt, and the thinking
            // budget is 75% of THAT), so an 8192 window capped a reply at ~7.7k
            // tokens however high the user set the limit -- and a reasoning model
            // that spent it produced no answer at all. A quantized cache pays for
            // the bigger window: MEASURED on Qwen3.5-9B UD-Q4_K_XL, ggml_metal,
            // peak physical footprint is 1697 MB at q8_0/32768 against the 1118 MB
            // that f16/8192 already cost, and q8_0/16384 (1152 MB) is a wash.
            ContextLength = 32768,
            DeclaredContextLength = 262_144,
            // q8_0, not f16: the KV cache is the only thing that grows with the
            // conversation, and on Metal it is charged twice. MEASURED on ggml_metal
            // after the fused graphs learned block-quantized K/V: 22.4 KiB/token
            // against f16's 41.8, at decode parity (Qwen3.6-35B-A3B 75.5 vs 76.0
            // tok/s, within noise), with a two-needle recall test at 7,490 tokens
            // returning both planted values. Qwen3.5/3.6 take the fused graph, whose
            // native side is dtype-generic; Gemma 4 does not and stays on f16.
            KvCacheDtype = "q8_0",
            Sampling = new CatalogSampling(0.7f, 20, 0.8f, 0.0f),
            SupportsThinking = true,
            License = ApacheLicense,
            Notes = "catalog.model.qwen35Size9b.notes",
        },
        // The phone-tier LFM3 entries (ModelCatalog.Lfm3.cs).
        Lfm3Text(),
        Lfm3Omni(),
        // Spoken conversations (ModelCatalog.Sophon.cs).
        SophonRealtime(),
        SophonRealtimeV2(),
        new CatalogModel
        {
            Id = "qwen3.8-27b-iq3xxs",
            DisplayName = "Qwen3.8 27B",
            Family = CatalogFamily.Qwen38,
            Kind = CatalogArchitectureKind.Dense,
            Parameters = "27B",
            Quantization = "UD-IQ3_XXS",
            // config/qwen3.8-27b-metal-dflash2.json's files, pinned at the same revisions:
            // unsloth 4ca720788d1e01f1bff70c033e0d0028fd02e502 and z-lab
            // 2d9571f8ce46e151f61c6499c99dee6079e1d610, sizes and LFS ids read from the tree
            // API on 2026-11-05.
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "Qwen3.8-27B-UD-IQ3_XXS.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-IQ3_XXS.gguf",
                    10_934_860_704, "c0b7c3038681ed2e3040456c1dd45f9858b6c2290bed172c70388a94874f3eee"),
                new CatalogFile(CatalogFileRole.Projector, "mmproj-BF16.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4ca720788d1e01f1bff70c033e0d0028fd02e502/mmproj-BF16.gguf",
                    931_146_432, "83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53", Optional: true),
                // Q4_K_M, not Q8_0: the smaller drafter was the faster one on ggml_metal
                // (the config's own measurements).
                new CatalogFile(CatalogFileRole.Draft, "Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
                    "https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/resolve/2d9571f8ce46e151f61c6499c99dee6079e1d610/Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
                    1_143_006_816, "1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd", Optional: true),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Video,
            // 32, not 24: the weights are mapped, not charged, but a dense model reads all
            // of them for every token, so they must stay resident beside what the app
            // allocates. MEASURED in the Debug Mac app on 2026-11-05 (M5 Pro, ggml_metal,
            // chat-e2e.py's seven scenarios with the projector and the drafter, LeanCaches):
            // phys_footprint_peak 9.9 GB, so 10.9 GB of weights + 1.1 GB of drafter + 9.9 GB
            // plus macOS is about 27 GB. (The 1-bit build that fits a phone, UD-IQ1_S at
            // 6.2 GB, was withdrawn on 2026-09-07 for quality.)
            MinDeviceMemoryGB = 32,
            // A qwen35 hybrid: one layer in four is full attention and the rest keep a
            // fixed linear-attention state, so a token costs about 35 KB of K/V at q8_0,
            // charged twice on Metal. The qwen35 fused graph reads q8_0 at decode parity.
            ContextLength = 32768,
            DeclaredContextLength = 262_144,
            KvCacheDtype = "q8_0",
            // MEASURED on the UD-Q4_K_XL file this entry replaced: the engine's desktop
            // defaults grew the app's footprint to 18.8 GB over chat-e2e.py's seven scenarios
            // (the machine fell to 0.1 GB free with 10.6 GB compressed); the phone's budget
            // held it at 8.8 GB with the same 99.6-99.7% prompt reuse.
            LeanCaches = true,
            // The publisher's non-thinking settings, as for Qwen3.5 9B: the app starts
            // with thinking off.
            Sampling = new CatalogSampling(0.7f, 20, 0.8f, 0.0f),
            // The config's drafter settings, measured on an M5 Pro (ggml_metal, greedy, 512-token
            // answers): 7 drafts with every one verified gave 38.6-44 tok/s on code against
            // 20.6 plain; 5 drafts and the default confidence gate were both slower. 2026-11-09,
            // eng/qwen38-engine-bench.py: long generation 34.5 tok/s (plain 21.3), 49.7 after a
            // 4K-token prompt. DFlash2 stays the drafter: Tencent's DSpine (converted locally, no
            // published GGUF) was faster only after 4K-8K prompts (65.0) and tied elsewhere.
            // On ggml_cuda, the backend the desktop app picks on an NVIDIA GPU, the same files run with the
            // engine's own choice of each window (config/qwen3.8-27b-cuda-dflash2.json): on an A40,
            // 2026-12-27, it decoded code 4%, prose 10% and rewritten text 55% faster than these seven
            // drafts, and 16 requests at once at 2.5 times their speed. It is not measured on ggml_metal.
            DraftTuning = new CatalogDraftTuning("ggml_metal", MaxDraftTokens: 7, MinDraftProb: 0f),
            SupportsThinking = true,
            License = ApacheLicense,
            Notes = "catalog.model.qwen38Size27b.notes",
        },
        // Muse-Glimmer 1.5 30B at INT4 (ModelCatalog.MuseGlimmer15.cs).
        MuseGlimmer15(),
        new CatalogModel
        {
            Id = "muse-glimmer-30b-q4kxl",
            DisplayName = "Muse-Glimmer 30B",
            Family = CatalogFamily.MuseGlimmer,
            Kind = CatalogArchitectureKind.Dense,
            Parameters = "30B",
            Quantization = "UD-Q4_K_XL",
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
                    Hf("unsloth/Muse-Glimmer-30B-GGUF", "faa5b025c584459c13febfa5c59883516710ae39", "Muse-Glimmer-30B-UD-Q4_K_XL.gguf"),
                    15_878_222_368, "82bece304887a313ece08400bc030f6066c7bff5b906b0cd40308ec8a409fd38"),
                new CatalogFile(CatalogFileRole.Projector, "mmproj-Muse-Glimmer-30B-Q8_0.gguf",
                    Hf("unsloth/Muse-Glimmer-30B-GGUF", "faa5b025c584459c13febfa5c59883516710ae39", "mmproj-Muse-Glimmer-30B-Q8_0.gguf"),
                    2_051_685_088, "01ff73c95108e1754a4c145176c6d3ba44338942285cb87dcac7f4f193192ea2", Optional: true),
                // DFlash is optional: acceleration depends on backend and sampler.
                new CatalogFile(CatalogFileRole.Draft, "dflash-kquant.gguf",
                    "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/dflash-kquant.gguf",
                    1_631_205_312, "27d9a805fa29b943cfb6ad4843367cd4eaaaf06bd452d8cc3e00a2cd18a677bc", Optional: true),
            },
            Modalities = CatalogModalities.Image,
            // 32 for the same reason as Qwen3.8 27B: a dense 15.9 GB read for every token
            // beside the app. MEASURED in the Mac app (M5 Pro, ggml_metal, chat-e2e.py's
            // seven scenarios): footprint 10.9 GB at its highest (2026-09-30, the legacy model).
            // Re-measured 2026-11-20 on the shared decoder runtime, the entry's settings, beside
            // the legacy model in the same session: footprint 13.4 GB at its highest (legacy
            // 12.7), system wired 22.5 GB (legacy 26.6); the vision tower loads whenever its file
            // is installed. The 0.7 GB more footprint is ggml-metal buffers (vmmap's "shared
            // memory", +0.6 GB dirty, +91 buffers after an image turn): the graph tower keeps its
            // programs' compute for replay (0.26-0.38 GB for chat-e2e's 1350-row image by its sizing), with
            // the runtime's step graphs; the caches are small (2 KV heads: 54 MB of rings). The
            // legacy per-op tower wired 4-5 GB more during an image, outside its footprint, so the
            // app causes less memory on the runtime.
            MinDeviceMemoryGB = 32,
            ContextLength = 32768,
            DeclaredContextLength = 131_072,
            // q8_0 MEASURED on ggml_metal: a 1,542-word answer (2,404 tokens) that grew the
            // full-attention layers past 8,192 rows mid-reply came out clean, at 17.0 tok/s
            // against the CLI's 17.2. On the runtime (2026-11-20) the story turn decodes at 17.0
            // tok/s (legacy 17.1), and a new chat reuses 99.7% of its prompt (legacy 62%: its
            // ring capped reuse at 4,352 tokens), first token 0.8 s against 8.2 s.
            KvCacheDtype = "q8_0",
            LeanCaches = true,
            // The model card's recommendation (the GGUF carries no sampling metadata).
            Sampling = new CatalogSampling(1.0f, 64, 0.95f, 0.0f),
            SupportsThinking = true,
            License = ApacheLicense,
            Notes = "catalog.model.museGlimmer30b.notes",
        },
        // Qwen4-35B-A3B at UD-Q4_K_XL (ModelCatalog.Qwen4.cs), for a 48 GB Mac.
        Qwen4Moe(),
        // Mistral 5 Nano 95B-A7B at UD-IQ2_XXS (ModelCatalog.Mistral5.cs), for a 48 GB Mac.
        Mistral5Nano(),
        new CatalogModel
        {
            // The fastest Flash Next on a 48 GB Mac (config/qwen3.8-flash-next.json): ISTA-DASLab's GSQ-RCO Q2_0 with
            // the DFlash2 drafter. Its own id: "Q2_0" alone is also the name of an unsloth UD export, a different file.
            Id = "qwen3.8-flash-next-gsq-q2-0",
            DisplayName = "Qwen3.8 Flash Next",
            Family = CatalogFamily.Qwen38FlashNext,
            Kind = CatalogArchitectureKind.MixtureOfExperts,
            Parameters = "catalog.model.qwen38FlashNext.parameters",
            Quantization = "GSQ-RCO Q2_0",
            // Two gguf-split shards (pinned and read at ed59f92082b1e93c0e96d60a8b11aab089b52f09 on 2026-11-08): the
            // trunk with the experts, then the 28.8 GB n-gram table. The engine is pointed at the first.
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
                    Hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
                        "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"),
                    37_623_740_192, "69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720"),
                new CatalogFile(CatalogFileRole.WeightsShard, "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf",
                    Hf("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "ed59f92082b1e93c0e96d60a8b11aab089b52f09",
                        "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"),
                    28_800_138_432, "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
                FlashNextProjector(),
                FlashNextDFlash2Draft(),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Video,
            // 66.4 GB of weights on a 48 GB Mac, by design, as with the Q2_K_XL entry: the engine copies every layer's
            // most-routed experts into fixed and window GPU slots (26.0 GB of the 34.0 GB of experts in the app on the
            // M5 Pro, 97.3% of the profiled routes) and reads the others and the n-gram table from the SSD on demand.
            MinDeviceMemoryGB = 48,
            // The n-gram table (shard 2) plus the experts outside the slots (33,973,878,784 bytes less 26.0 GB). The
            // slots are resident weights here, beside the 3.65 GB of dense weights.
            WeightsPagedFromDiskBytes = 28_800_138_432 + 7_973_878_784,
            ContextLength = 32768,
            DeclaredContextLength = 262_144,
            // f16 whatever the setting says: what these entries were measured with, and the only format that the fastest
            // kernels of the sparse attention read (Qwen4, on the same runtime, decodes 4 to 11% slower with q8_0).
            KvCacheDtype = "f16",
            KeepsKvCacheDtype = true,
            LeanCaches = true,
            // The publisher's sampling defaults (general.sampling).
            Sampling = new CatalogSampling(1.0f, 20, 0.95f, 0.0f),
            // No DraftTuning: the DFlash2 drafter's engine defaults (block drafts of up to 6, gate 0.5) are what was
            // measured. M5 Pro (48 GB), the server with config/qwen3.8-flash-next.json (2026-11-09): long-generation
            // decode 50-51 tok/s, 4K-token prompt TTFT 4.4-4.6 s, 16K 17.2-17.6 s, four requests at once 55.5-56.3
            // tok/s in all. Those runs read the hyper-connection matrices as Q8_0 (TS_Q4E_HC_Q8=1), which the desktop
            // app now sets at startup (MauiProgram.ApplyDesktopEngineSettings).
            SupportsThinking = true,
            Experimental = true,
            License = "Qwen Community License 1.0",
            Notes = "catalog.model.qwen38FlashNextGsqQ20.notes",
        },
        new CatalogModel
        {
            Id = "qwen3.8-flash-next-q2kxl",
            DisplayName = "Qwen3.8 Flash Next",
            Family = CatalogFamily.Qwen38FlashNext,
            Kind = CatalogArchitectureKind.MixtureOfExperts,
            Parameters = "catalog.model.qwen38FlashNext.parameters",
            Quantization = "UD-Q2_K_XL",
            // Published as four gguf-split shards in the repo's UD-Q2_K_XL folder (the last is the n-gram table); the
            // engine is pointed at the first and opens the others beside it by name.
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf"),
                    10_946_618, "297e174dc185f2bf3ab1856461059cb8a05aa741bc27edf42461cde87e5420af"),
                new CatalogFile(CatalogFileRole.WeightsShard, "Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf"),
                    49_732_486_272, "a4782511810bb61bd6b3236607a0aad05b1bfa04b90356defd202bb17e7db16d"),
                new CatalogFile(CatalogFileRole.WeightsShard, "Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf"),
                    1_037_181_344, "4dffc4a1cea7ad484f2d5c711b747840e459b040b636cc8ddaa524d01e60662e"),
                new CatalogFile(CatalogFileRole.WeightsShard, "Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf"),
                    28_800_138_432, "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36"),
                FlashNextProjector(),
                FlashNextDraft(),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Video,
            // 79.6 GB of weights on a 48 GB Mac, by design: a token reads 16 rows of the 28.8 GB
            // n-gram table and 10 of each layer's 512 experts, and the engine reads exactly those
            // from the SSD. On a 48 GiB Mac its planner keeps every layer's most-routed experts in
            // fixed GPU slots (14.4 GB, ranked by the routing profile it records) and reads the
            // others with parallel pread into GPU window slots sized from the RAM left (about 14 GB),
            // so the GPU computes every route (see docs/models/qwen38-flash-next.md).
            MinDeviceMemoryGB = 48,
            // The n-gram table (28,800,138,240 bytes) plus the routed experts outside the fixed slots: 46.0 GB less the
            // 14 GB the slots hold, which is what the old whole-layer plan left on the host, the first 33 layers' experts.
            // The window slots hold a working set of those, not all of them.
            WeightsPagedFromDiskBytes = 28_800_138_240 + 32_047_104_000,
            // 12 of the 48 layers hold K/V (two 256-wide heads) plus a 128-wide sparse-attention
            // index key: about 27 KiB a token in f16.
            ContextLength = 32768,
            DeclaredContextLength = 262_144,
            // f16 whatever the setting says, as in the GSQ entry above.
            KvCacheDtype = "f16",
            KeepsKvCacheDtype = true,
            LeanCaches = true,
            // The defaults the publisher embedded in the GGUF (general.sampling).
            Sampling = new CatalogSampling(1.0f, 20, 0.95f, 0.0f),
            // No DraftTuning: the engine's defaults are config/qwen3.8-flash-next.json's measured
            // settings (three drafts, the per-token head's gate, drafts verified as one batched
            // forward on ggml_metal). MEASURED with the CLI on an M5 Pro (48 GB, 256-token answers):
            // greedy 30.9 / 21.3 / 28.3 tok/s on code / prose / a list against 19.2 / 19.9 / 20.7
            // plain; with these sampling settings 27.0 / 20.6 / 32.7.
            SupportsThinking = true,
            Experimental = true,
            License = "Qwen Community License 1.0",
            EarlierWeights = new[]
            {
                new[]
                {
                    new CatalogEarlierRelease("Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf", 10_946_624),
                    new CatalogEarlierRelease("Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf", 49_979_779_296),
                    new CatalogEarlierRelease("Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf", 28_878_402_944),
                },
            },
            Notes = "catalog.model.qwen38FlashNext.notes",
        },
        new CatalogModel
        {
            // A separate artifact identity: the working 32 GB Windows/CUDA configuration
            // uses IQ1_M, not the Q2_K_XL files of the existing 48 GB entry.
            Id = "qwen3.8-flash-next-iq1m",
            DisplayName = "Qwen3.8 Flash Next",
            Family = CatalogFamily.Qwen38FlashNext,
            Kind = CatalogArchitectureKind.MixtureOfExperts,
            Parameters = "catalog.model.qwen38FlashNext.parameters",
            Quantization = "UD-IQ1_M",
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf"),
                    10_946_618, "b0d883bb9464021f31074145af74bfc2aa2d4bf0cf506f26f6f5107f4ca6ce17"),
                new CatalogFile(CatalogFileRole.WeightsShard, "Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf"),
                    39_196_009_888, "bddcd79634ccddbb2e0951345c73c6ae8bd7b12594f55a2a529474701757391e"),
                new CatalogFile(CatalogFileRole.WeightsShard, "Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf",
                    Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf"),
                    28_800_138_432, "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6"),
                FlashNextProjector(),
                FlashNextDraft(),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.Video,
            // The upload before this one, 6.5 GB larger, was validated with 32 GB system RAM and 16 GB CUDA VRAM. These are
            // mixed quantizations; 68.0 GB is storage, not a requirement to keep every byte in RAM.
            // On that device 40/48 expert layers (28,993,126,400 bytes of this upload, summed from GGUF
            // tensor headers) and the 28.8 GB n-gram table are read from the mapping on demand.
            // The automatic planner adjusts expert placement to accelerator memory;
            // throughput and page-cache headroom vary with the device and SSD.
            MinDeviceMemoryGB = 32,
            WeightsPagedFromDiskBytes = 28_800_138_240 + 28_993_126_400,
            ContextLength = 32768,
            DeclaredContextLength = 262_144,
            KvCacheDtype = "f16",
            KeepsKvCacheDtype = true,
            LeanCaches = true,
            Sampling = new CatalogSampling(1.0f, 20, 0.95f, 0.0f),
            SupportsThinking = true,
            Experimental = true,
            License = "Qwen Community License 1.0",
            EarlierWeights = new[]
            {
                new[]
                {
                    new CatalogEarlierRelease("Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf", 10_946_624),
                    new CatalogEarlierRelease("Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf", 49_988_981_792),
                    new CatalogEarlierRelease("Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf", 24_538_827_360),
                },
            },
            Notes = "catalog.model.qwen38FlashNextIq1m.notes",
        },
        new CatalogModel
        {
            // The set config/qwen-image-2.1.json downloads: the DiT is only the diffusion
            // transformer, and the VAE, the Qwen3-VL-8B text encoder and its vision
            // projector are separate files (see DiffusionCompanions).
            Id = "qwen-image-2.1-q4km",
            DisplayName = "Qwen-Image 2.1",
            Family = CatalogFamily.QwenImage,
            Kind = CatalogArchitectureKind.Diffusion,
            Parameters = "catalog.model.qwenImage21.parameters",
            Quantization = "catalog.model.qwenImage21.quantization",
            Files = new[]
            {
                new CatalogFile(CatalogFileRole.Weights, "qwen_image_2.1_Q4_K_M.gguf",
                    Hf("Abiray/Qwen-Image-2.1-GGUF", "c9dd12108f53974cd1e0abd708df042d6df0ca8d", "qwen_image_2.1_Q4_K_M.gguf"),
                    4_189_343_904, "dc956c958fbfa1d5c64ec316d7e865283d17d97a9eb332a4a74a4d63afaae9a5"),
                QwenImage21TextEncoder(),
                QwenImage21Vae(),
                QwenImage21VisionProjector(),
            },
            Modalities = CatalogModalities.Image | CatalogModalities.ImageOutput,
            MinDeviceMemoryGB = 24,
            // A diffusion model holds no KV cache; generation size and steps are chosen
            // per request (ImageTurns).
            ContextLength = 0,
            KvCacheDtype = "f16",
            Sampling = new CatalogSampling(1.0f, 0, 1.0f, 0.0f),
            License = QwenImageLicense,
            Notes = "catalog.model.qwenImage21.notes",
        },
        // Qwen-Image-2.1-Turbo (unsloth/Qwen-Image-2.1-Turbo-GGUF at 5d1f9f75, read on 2026-10-18;
        // AtomicChat's files before that): the 2.1 transformer distilled to 8 steps at CFG 1 on its
        // own fixed schedule. The GGUF names only its architecture and has the base checkpoint's
        // tensors, so the entry declares the variant (ImageVariant, published by DiffusionCompanions)
        // instead of the engine guessing from the file name. The VAE, text encoder and projector are
        // the base entry's files, byte for byte: an install that has either entry links them from
        // there instead of downloading them again (ModelStore).
        // Q5_K_S rather than the card's recommended Q4_K_M: 0.3 GB more, the same speed (7.97 vs
        // 7.94 s/step at 1024x1024 on an M5 Pro), and closer to the F16 transformer on every prompt
        // measured (mean PSNR 22.4 vs 20.3 dB; the card's LPIPS against BF16 0.103 vs 0.153).
        QwenImage21Turbo(
            id: "qwen-image-2.1-turbo-q5ks",
            weights: new CatalogFile(CatalogFileRole.Weights, "qwen-image-2.1-turbo-Q5_K_S.gguf",
                QwenImageTurboUrl("qwen-image-2.1-turbo-Q5_K_S.gguf"),
                4_501_948_224, "72d93eb6f5d7be1a619c34f525393d001bc2fb9485d087f63c8462932b40177d"),
            quantization: "catalog.model.qwenImage21TurboQ5ks.quantization",
            // Measured like the base entry: the CLI's peak footprint for an edit at 1248x832
            // (CatalogTests.MeasuredOnAMac).
            minDeviceMemoryGB: 24,
            notes: "catalog.model.qwenImage21TurboQ5ks.notes"),
        // The transformer closest to the full-precision Turbo (the card's LPIPS against BF16:
        // Q8_0 0.036, Q5_K_S 0.103), for the tier that holds 3.1 GB more weights. It keeps the
        // shared Q4_K_M encoder, so its notes claim no more than the transformer's measurement.
        QwenImage21Turbo(
            id: "qwen-image-2.1-turbo-q8-0",
            weights: new CatalogFile(CatalogFileRole.Weights, "qwen-image-2.1-turbo-Q8_0.gguf",
                QwenImageTurboUrl("qwen-image-2.1-turbo-Q8_0.gguf"),
                7_640_860_480, "399d2ddc3636f36456e2f5bfa57187da4e38721bc046430317f42a9eab5b1712"),
            quantization: "catalog.model.qwenImage21TurboQ8.quantization",
            minDeviceMemoryGB: 32,
            notes: "catalog.model.qwenImage21TurboQ8.notes"),
        MiniMaxH3(
            id: "minimax-h3-fl2va-q4k",
            displayName: "MiniMax-H3",
            denoiser: new CatalogFile(CatalogFileRole.Weights, "minimax_h3_fl2va_pruned-Q4_K.gguf",
                Hf("unsloth/MiniMax-H3-GGUF", MiniMaxH3GgufCommit, "minimax_h3_fl2va_pruned-Q4_K.gguf"),
                11_420_663_904, "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"),
            referenceDenoiser: new CatalogFile(CatalogFileRole.SecondaryWeights, "minimax_h3_ref2va_pruned-Q4_K.gguf",
                Hf("unsloth/MiniMax-H3-GGUF", MiniMaxH3GgufCommit, "minimax_h3_ref2va_pruned-Q4_K.gguf"),
                11_381_096_544, "2fa5840021cf6967843eaeefde9aaa277e540de02986d5ee3d5b0e6a7a8c9dec"),
            modalities: CatalogModalities.Image | CatalogModalities.Video | CatalogModalities.Audio,
            notes: "catalog.model.minimaxH3.notes"),
        // MiniMax-H3-Image: Unsloth's GGUFs of Comfy-Org's pruned DiT, Comfy-Org's image VAE, and the MiniMax-H3
        // entry's text encoder and tokenizer files, byte for byte (an installation that has either links them
        // from there). Read from the Hugging Face tree API on 2026-11-19 (LFS object ids at the pinned commits),
        // equal to config/minimax-h3-image*.json and to the copies the validation runs downloaded.
        // Q4_K_M: the 32 GB tier. Its largest phase is the text encoder's (18.2 GB of weights and 0.6 GB of
        // working memory), and the pipeline releases it before the denoise wherever the GPU's working set cannot
        // hold both (a 32 GB Mac's is about 22.9 GB). Quality against the bf16 DiT is measured
        // (docs/models/minimax-h3-image.md#quantizations): the furthest of the quantizations, 17.3 dB mean PSNR.
        MiniMaxH3Image(
            id: "minimax-h3-image-q4km",
            weights: new CatalogFile(CatalogFileRole.Weights, "minimax_h3_image_pruned-Q4_K_M.gguf",
                MiniMaxH3ImageGgufUrl("minimax_h3_image_pruned-Q4_K_M.gguf"),
                12_721_119_968, "ef784687ff25a974191d00f941388060ef971286fbd2e98b2769fa78c8d599a8"),
            quantization: "catalog.model.minimaxH3ImageQ4km.quantization",
            minDeviceMemoryGB: 32,
            notes: "catalog.model.minimaxH3ImageQ4km.notes"),
        // Q8_0: the closest to the bf16 DiT (22.9-28.4 dB on the photographic prompts), measured on a 48 GB M5 Pro
        // at 29.9 GB wired for a 2048x2048 picture. Its denoise alone (22.0 GB of weights and 3.1 GB of working
        // memory at 2048x2048) is past a 32 GB Mac's GPU working set, so it starts at 48 GB.
        MiniMaxH3Image(
            id: "minimax-h3-image-q8-0",
            weights: new CatalogFile(CatalogFileRole.Weights, "minimax_h3_image_pruned-Q8_0.gguf",
                MiniMaxH3ImageGgufUrl("minimax_h3_image_pruned-Q8_0.gguf"),
                22_026_760_928, "ff5ed88d968e9fc3c3352101592ba83f963879ae3118ce9ab9eb7946aad70255"),
            quantization: "catalog.model.minimaxH3ImageQ8.quantization",
            minDeviceMemoryGB: 48,
            notes: "catalog.model.minimaxH3ImageQ8.notes"),
        Ltx25Distilled(),
    }.Concat(ExtendedModels()).ToArray();

    // Qwen-Image-2.1's companions, shared by its base and Turbo entries: one set of bytes, so a
    // second entry links the first one's copies. Pinned at the revisions config/qwen-image-2.1.json uses.
    private static CatalogFile QwenImage21TextEncoder() => new(CatalogFileRole.TextEncoder, "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        5_027_784_800, "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2");

    private static CatalogFile QwenImage21Vae() => new(CatalogFileRole.Vae, "qwen_image_2.1_vae_bf16.safetensors",
        "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/ace0edeb3791a594ddfa36ed5f41a178a394e921/vae/qwen_image_2.1_vae_bf16.safetensors",
        675_509_688, "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9");

    // Required, unlike a chat model's projector. Making a picture from words does not use it,
    // but editing a photo refuses to run without it, and an optional file here could never be
    // added later: the Models page's "add vision" action fetches a chat model's Projector, not
    // this role. Optional, a download with optional files switched off made a model that
    // advertises photo editing and cannot do it.
    private static CatalogFile QwenImage21VisionProjector() => new(CatalogFileRole.VisionProjector, "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/f982a07559d4a2f6c8744d840bf6fccab30eea96/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        1_159_029_824, "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38");

    private static string QwenImageTurboUrl(string file) =>
        $"https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/5d1f9f759ea877ae556cda88dbec958b62ad3809/{file}";

    /// <summary>A Qwen-Image 2.1 Turbo entry: one of the Unsloth Turbo denoisers plus the base
    /// entry's companions.</summary>
    private static CatalogModel QwenImage21Turbo(
        string id, CatalogFile weights, string quantization, int minDeviceMemoryGB, string notes) => new()
    {
        Id = id,
        DisplayName = "Qwen-Image 2.1 Turbo",
        Family = CatalogFamily.QwenImage,
        Kind = CatalogArchitectureKind.Diffusion,
        Parameters = "catalog.model.qwenImage21Turbo.parameters",
        Quantization = quantization,
        Files = new[] { weights, QwenImage21TextEncoder(), QwenImage21Vae(), QwenImage21VisionProjector() },
        Modalities = CatalogModalities.Image | CatalogModalities.ImageOutput,
        MinDeviceMemoryGB = minDeviceMemoryGB,
        ContextLength = 0,
        KvCacheDtype = "f16",
        Sampling = new CatalogSampling(1.0f, 0, 1.0f, 0.0f),
        // 8 steps on its published schedule at CFG 1, whatever the file is called.
        ImageVariant = QwenImageVariant.Turbo,
        License = QwenImageLicense,
        Notes = notes,
    };

    private static CatalogFile FlashNextProjector() => new(CatalogFileRole.Projector, "mmproj-BF16.gguf",
        Hf("unsloth/Qwen3.8-Flash-Next-GGUF", FlashNextCommit, "mmproj-BF16.gguf"),
        907_542_944, "2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355", Optional: true);

    // The shared-vocabulary head is supported; the repository's other MTP exports are not interchangeable.
    // Validated on 2026-10-07; the same bytes at upstream revision f5d175de2cf7f720d45d6064019a81fcf056e986 (2026-12-27).
    private static CatalogFile FlashNextDraft() => new(CatalogFileRole.Draft, "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        2_786_568_256, "5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6", Optional: true);

    // The DFlash2 drafter for Flash Next (the GGUF's architecture is dflash, which routes it to the block drafter).
    // Verified against upstream revision 4f5a39be8f0a9e9a573ac9824251830a8f4096d9 on 2026-11-08.
    private static CatalogFile FlashNextDFlash2Draft() => new(CatalogFileRole.Draft, "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
        "https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/resolve/4f5a39be8f0a9e9a573ac9824251830a8f4096d9/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
        362_124_704, "2f174e593998c77df0eb7ca13961915a26f25f7944d784a1838e1856e857ff0d", Optional: true);

    // The files MiniMax-H3 and MiniMax-H3-Image share: the Qwen3-VL-32B text encoder (truncated to the 50 layers
    // H3 reads, and carrying the Qwen3-VL vision tower that presents a photo to the prompt) and the loose tokenizer
    // files its GGUF does not carry. One definition, so every entry lists the same bytes and an installation with
    // one entry links the others' copies (ModelStore.SharedCopy) instead of fetching 18.2 GB again. Pinned at
    // unsloth/MiniMax-H3-GGUF d629413c and MiniMaxAI/MiniMax-H3 42ed227e, the revisions the configs download. The
    // MiniMax-H3 entry downloads its denoisers and VAEs from the same d629413c, as config/minimax-h3-fl2va.json does.
    // (Unsloth squashed that repository's history into babc040e on 2026-10-16; Hugging Face still serves d629413c,
    // and babc040e holds the same files.)
    private const string MiniMaxH3GgufCommit = "d629413c2e5b51b38c453668b75ca3b06ca92703";
    private const string MiniMaxH3ProcessorCommit = "42ed227ee7df40d41602854ae760620d6eb651fe";

    private static CatalogFile MiniMaxH3TextEncoder() => new(CatalogFileRole.TextEncoder, "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        $"https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/{MiniMaxH3GgufCommit}/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        18_218_065_024, "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc");

    // The text encoder's GGUF carries no tokenizer. tokenizer_config.json is the only place its vision markers are
    // defined; without it a photo cannot be placed in the prompt (MiniMaxH3Requests.RequireVisionTokens).
    private static CatalogFile[] MiniMaxH3Tokenizer() =>
    [
        new(CatalogFileRole.Tokenizer, "vocab.json", MiniMaxH3ProcessorUrl("vocab.json"),
            2_776_833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        new(CatalogFileRole.Tokenizer, "merges.txt", MiniMaxH3ProcessorUrl("merges.txt"),
            1_671_839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
        new(CatalogFileRole.Tokenizer, "tokenizer_config.json", MiniMaxH3ProcessorUrl("tokenizer_config.json"),
            11_003, "a07e942ac874baa13758de8d1fbdb186683cc03416b5589e1b6671c6b3057c68"),
    ];

    private static string MiniMaxH3ProcessorUrl(string file) =>
        $"https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/{MiniMaxH3ProcessorCommit}/processor/{file}";

    private static string MiniMaxH3ImageGgufUrl(string file) =>
        $"https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/resolve/0d25c7349e007529691bbc0f4426b579fce7de01/{file}";

    /// <summary>
    /// The terms of MiniMax-H3-Image's license (MiniMaxAI/MiniMax-H3-Image @8ced6006, whose LICENSE was last
    /// changed on 2026-11-11), accepted before an entry's first download. The revision is the SHA-256 of the text
    /// the app ships (<c>Catalog/Licenses/</c>); Unsloth's GGUF repository carries the version before that change,
    /// which differs in the authorization link only, and is not what the app shows.
    /// </summary>
    /// <remarks>Read through a holder class: <see cref="BuiltIn"/>'s initializer reads it, and a static field of this
    /// class declared below that initializer would still be null then.</remarks>
    internal static CatalogLicenseTerms MiniMaxH3ImageTerms => MiniMaxH3ImageLicenseTerms.Terms;

    private static class MiniMaxH3ImageLicenseTerms
    {
        internal static readonly CatalogLicenseTerms Terms = new()
        {
            Id = "minimax-h3-image-community-license",
            Revision = "0ec3bb5e6d9e885fa2aaf15e84689e50fd51f42b53fa24d3a64ed9d8c76d423b",
            Title = MiniMaxH3ImageLicense,
            Summary = "catalog.terms.minimaxH3Image.summary",
            Url = "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE",
            TextResource = "minimax-h3-image-community-license.txt",
        };
    }

    /// <summary>
    /// A MiniMax-H3-Image entry: one of Unsloth's GGUFs of the pruned DiT, the image VAE, and the text encoder and
    /// tokenizer files the MiniMax-H3 entry has too. Pictures from a description, and edits of up to 16 attached
    /// photos (<c>&lt;Picture n&gt;</c> in the prompt names them in order); made through ImageTurns, as
    /// Qwen-Image's are.
    /// </summary>
    private static CatalogModel MiniMaxH3Image(
        string id, CatalogFile weights, string quantization, int minDeviceMemoryGB, string notes) => new()
    {
        Id = id,
        DisplayName = "MiniMax-H3-Image",
        Family = CatalogFamily.MiniMaxH3Image,
        Kind = CatalogArchitectureKind.Diffusion,
        Parameters = "catalog.model.minimaxH3Image.parameters",
        Quantization = quantization,
        Files =
        [
            weights,
            MiniMaxH3TextEncoder(),
            new CatalogFile(CatalogFileRole.Vae, "minimax_h3_image_vae_fp16.safetensors",
                "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/0bb149f51e3156ed4b90dd45d5620346bfe1df8f/vae/minimax_h3_image_vae_fp16.safetensors",
                1_168_505_312, "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af"),
            .. MiniMaxH3Tokenizer(),
        ],
        // A photo is what an edit starts from (the text encoder's vision tower presents it), not something to
        // describe in words.
        Modalities = CatalogModalities.Image | CatalogModalities.ImageOutput,
        MinDeviceMemoryGB = minDeviceMemoryGB,
        // A diffusion model holds no KV cache; the picture's size and steps are chosen per request (ImageTurns).
        ContextLength = 0,
        KvCacheDtype = "f16",
        Sampling = new CatalogSampling(1.0f, 0, 1.0f, 0.0f),
        License = MiniMaxH3ImageLicense,
        LicenseTerms = MiniMaxH3ImageTerms,
        Notes = notes,
    };

    /// <summary>
    /// A MiniMax-H3 entry: its primary FL2VA denoiser, the companion Ref2VA denoiser, and
    /// the files they share. Video Studio switches denoisers per shot while keeping the
    /// shared text encoder and VAEs loaded with the model.
    /// </summary>
    private static CatalogModel MiniMaxH3(
        string id, string displayName, CatalogFile denoiser, CatalogFile referenceDenoiser,
        CatalogModalities modalities, string notes) => new()
    {
        Id = id,
        DisplayName = displayName,
        Family = CatalogFamily.MiniMaxH3,
        Kind = CatalogArchitectureKind.Diffusion,
        Parameters = "catalog.model.minimaxH3.parameters",
        Quantization = "catalog.model.minimaxH3.quantization",
        Files =
        [
            denoiser,
            referenceDenoiser,
            MiniMaxH3TextEncoder(),
            new CatalogFile(CatalogFileRole.Vae, "minimax_h3_video_vae_fp16.safetensors",
                Hf("unsloth/MiniMax-H3-GGUF", MiniMaxH3GgufCommit, "vae/minimax_h3_video_vae_fp16.safetensors"),
                5_207_808_496, "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
            // Required, not optional: without it every clip is silent, and an optional file of
            // a role the Models page never offers could not be added later.
            new CatalogFile(CatalogFileRole.AudioVae, "minimax_h3_audio_vae_fp32.safetensors",
                Hf("unsloth/MiniMax-H3-GGUF", MiniMaxH3GgufCommit, "vae/minimax_h3_audio_vae_fp32.safetensors"),
                605_254_808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
            .. MiniMaxH3Tokenizer(),
        ],
        Modalities = modalities | CatalogModalities.VideoOutput | CatalogModalities.AudioOutput,
        MinDeviceMemoryGB = 32,
        // A diffusion model holds no KV cache; the clip's size and length are chosen per
        // request (VideoTurns).
        ContextLength = 0,
        KvCacheDtype = "f16",
        Sampling = new CatalogSampling(1.0f, 0, 1.0f, 0.0f),
        License = MiniMaxH3License,
        // The entry's whole note, its memory and license sentences included: a translation
        // is of whole notes, never of pieces joined here.
        Notes = notes,
    };

    /// <summary>
    /// The ids earlier versions of this catalog shipped and this one no longer does: an
    /// entry re-pointed at another file (the id names the quantization, so
    /// <c>gemma-4-12b-q4kxl</c> became <c>gemma-4-12b-iq2m</c>) or withdrawn. What is stored
    /// under one of these names will never be loaded again, and is what the launch sweeps
    /// reclaim (<see cref="ModelStore.SweepOrphanedModels"/> and the prefix checkpoints).
    ///
    /// <para>
    /// An id in neither list is not reclaimed, because it is not necessarily an old one.
    /// On a Mac the Debug and Release builds share one models directory, and a build
    /// older than the catalog that installed a model does not know its id: a Release
    /// build from the day before, treating every id it did not know as retired, deleted
    /// the folders of the five entries the Debug build had just installed. So an id
    /// leaves <see cref="BuiltIn"/> by moving here, and <c>CatalogTests</c> holds every id
    /// the catalog has shipped so that it fails until one does. A retired id is never
    /// given to a new entry: every build that retired it would delete that entry's files.
    /// </para>
    /// </summary>
    public static IReadOnlyList<string> Retired { get; } = new[]
    {
        // Re-pointed at another file on 2026-09-05; gemma-4-12b-iq3xxs was the 12B between
        // the Q4_K_XL and UD-IQ2_M.
        "gemma-4-e4b-q4kxl",
        "gemma-4-12b-q4kxl",
        "gemma-4-12b-iq3xxs",
        "qwen3.5-9b-q4kxl",
        "qwen3.8-27b-iq2xxs",
        // Withdrawn on 2026-09-07.
        "gemma-4-e4b-q8",
        "gemma-4-26b-a4b-iq2xxs",
        "gpt-oss-20b-q8",
        "qwen3.6-35b-a3b-iq1m",
        "qwen3.8-27b-iq1s",
        "qwen-image-edit-2511-q2k",
        // Bonsai 1, replaced by Bonsai 2 27B on 2026-09-28.
        "bonsai-8b-q1-0",
        "bonsai-27b-q1-0",
        // Withdrawn on 2026-10-11.
        "gemma-4-12b-iq2m",
        // Re-pointed at Unsloth's files on 2026-10-18 (see Successors).
        "ltx-2.5-distilled-q4km",
        "qwen-image-2.1-turbo-adq4k",
        "qwen-image-2.1-turbo-q8",
        // Folded into MiniMax-H3's single catalog entry on 2026-10-19.
        "minimax-h3-ref2va-q4k",
        // Re-pointed at config/qwen3.8-27b-metal-dflash2.json's UD-IQ3_XXS + DFlash2 Q4_K_M
        // on 2026-11-05 (see Successors).
        "qwen3.8-27b-q4kxl",
        // Replaced by DeepSeek V4.1 Flash 1214 (see Successors).
        "deepseek-v4.1-flash-engramq5-q2k",
    };

    /// <summary>
    /// The entry that replaced each <see cref="Retired"/> entry re-pointed at another file of the
    /// same model. Before the launch sweep reclaims a retired folder it hands the successor what it
    /// can still use (<see cref="ModelStore.SweepOrphanedModels"/>): the companions both entries
    /// list, and what the user put in a sub-folder, such as LTX 2.5's Ingredients adapter in
    /// <c>loras/</c>, which comes from a gated repository and has no download in the app. Without
    /// it, re-pointing LTX 2.5's denoiser re-downloaded 29.1 GB of unchanged companions.
    /// </summary>
    public static IReadOnlyDictionary<string, string> Successors { get; } =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["ltx-2.5-distilled-q4km"] = "ltx-2.5-distilled-q4kxl",
            ["qwen-image-2.1-turbo-adq4k"] = "qwen-image-2.1-turbo-q5ks",
            ["qwen-image-2.1-turbo-q8"] = "qwen-image-2.1-turbo-q8-0",
            ["minimax-h3-ref2va-q4k"] = "minimax-h3-fl2va-q4k",
            ["qwen3.8-27b-q4kxl"] = "qwen3.8-27b-iq3xxs",
            ["deepseek-v4.1-flash-engramq5-q2k"] = "deepseek-v4.1-flash-1214-q2kxl",
        };

    /// <summary>Whether <paramref name="id"/> is one of the <see cref="Retired"/> ids.</summary>
    public static bool IsRetired(string id) => Retired.Contains(id, StringComparer.OrdinalIgnoreCase);

    public static CatalogModel? Find(string id) =>
        BuiltIn.FirstOrDefault(m => string.Equals(m.Id, id, StringComparison.OrdinalIgnoreCase));

    /// <summary>The entries a device with <paramref name="physicalMemoryGB"/> of RAM is offered.</summary>
    public static IReadOnlyList<CatalogModel> ForDevice(int physicalMemoryGB) =>
        BuiltIn.Where(m => m.MinDeviceMemoryGB <= physicalMemoryGB).ToList();

    /// <summary>
    /// Rounds a reported physical-memory figure (iOS reports slightly under the marketing
    /// number, e.g. 11.6 GB for a "12 GB" phone) to the marketing tier used by
    /// <see cref="CatalogModel.MinDeviceMemoryGB"/>.
    /// </summary>
    public static int DeviceMemoryTier(long physicalMemoryBytes)
    {
        double gb = physicalMemoryBytes / 1_000_000_000.0;
        int[] tiers = { 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024 };
        int best = tiers[0];
        foreach (int t in tiers)
        {
            if (gb + 0.75 >= t)
                best = t;
        }
        return best;
    }
}
