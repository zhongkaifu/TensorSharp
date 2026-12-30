using System.Text.Json;
using System.Text.RegularExpressions;
using TensorAgent.Core.Catalog;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Speculative;

namespace TensorAgent.Tests;

public sealed class CatalogTests
{
    [Fact]
    public void KnownModelWindowsAreNotTheDeviceDefaults()
    {
        foreach (CatalogModel model in ModelCatalog.BuiltIn.Where(m => m.ContextLength > 0))
        {
            Assert.True(model.DeclaredContextLength >= model.DesktopContextLength,
                $"{model.Id}: verified model context must cover the device window.");
        }

        Assert.Equal(1_048_576, ModelCatalog.Find("qwen4-35b-a3b-q4kxl")!.DeclaredContextLength);
        Assert.Equal(1_048_576, ModelCatalog.Find("mistral-5-nano-95b-a7b-iq2xxs")!.DeclaredContextLength);
        Assert.Equal(1_048_576, ModelCatalog.Find("muse-glimmer-1.5-30b-q4k")!.DeclaredContextLength);
        Assert.Equal(262_144, ModelCatalog.Find("qwen3.8-flash-next-q2kxl")!.DeclaredContextLength);
        Assert.Equal(131_072, ModelCatalog.Find("gemma-4-e4b-iq4xs")!.DeclaredContextLength);
        Assert.Equal(262_144, ModelCatalog.Find("gemma-4-26b-a4b-qat-q4kxl")!.DeclaredContextLength);
        Assert.Equal(131_072, ModelCatalog.Find("nemotron-h-8b-q4km")!.DeclaredContextLength);
        Assert.Equal(131_072, ModelCatalog.Find("nemotron-h-47b-q4km")!.DeclaredContextLength);
        Assert.Equal(262_144, ModelCatalog.Find("nemotron-3-nano-omni-30b-a3b-q4kxl")!.DeclaredContextLength);
        Assert.Equal(1_048_576, ModelCatalog.Find("nemotron-3.5-lightning-30b-a3b-mxfp4")!.DeclaredContextLength);
        Assert.Equal(1_048_576, ModelCatalog.Find("glm-5.3-flash-q2kxl")!.DeclaredContextLength);
        Assert.Equal(128_000, ModelCatalog.Find("lfm3-omni-2b-q4km")!.DeclaredContextLength);
        Assert.Equal(40_960, ModelCatalog.Find("sophon-realtime-4b-flash-q8-0")!.DeclaredContextLength);
        Assert.Equal(262_144, ModelCatalog.Find("sophon-realtime-v2-29b-q4km")!.DeclaredContextLength);
        Assert.Null(ModelCatalog.Find("qwen-image-2.1-q4km")!.DeclaredContextLength);
    }

    [Fact]
    public void BuiltInContainsExactlyTheApprovedModelIds()
    {
        string[] expected =
        {
            "gemma-4-e2b-q8",
            "gemma-4-e4b-iq4xs",
            "bonsai-2-27b-ptq1-0",
            "qwen3.5-9b-iq4xs",
            "lfm3-1.7b-q4km",
            "lfm3-omni-2b-q4km",
            "sophon-realtime-4b-flash-q8-0",
            "sophon-realtime-v2-29b-q4km",
            "qwen3.8-27b-iq3xxs",
            "muse-glimmer-1.5-30b-q4k",
            "muse-glimmer-30b-q4kxl",
            "qwen4-35b-a3b-q4kxl",
            "mistral-5-nano-95b-a7b-iq2xxs",
            "qwen3.8-flash-next-gsq-q2-0",
            "qwen3.8-flash-next-q2kxl",
            "qwen3.8-flash-next-iq1m",
            "qwen-image-2.1-q4km",
            "qwen-image-2.1-turbo-q5ks",
            "qwen-image-2.1-turbo-q8-0",
            "minimax-h3-fl2va-q4k",
            "minimax-h3-image-q4km",
            "minimax-h3-image-q8-0",
            "ltx-2.5-distilled-q4kxl",
            "gemma-4-26b-a4b-qat-q4kxl",
            "gemma-4-31b-q4-0",
            "qwen3.5-35b-a3b-q4km",
            "qwen3.6-35b-a3b-q4km",
            "qwen3.6-27b-q4km",
            "gpt-oss-20b-mxfp4",
            "nemotron-h-8b-q4km",
            "nemotron-h-47b-q4km",
            "nemotron-3-nano-omni-30b-a3b-q4kxl",
            "nemotron-3.5-lightning-30b-a3b-mxfp4",
            "mistral-small-3.1-24b-q4km",
            "hy-mt2-1.8b-q4km",
            "deepseek-v4.1-flash-1214-q2kxl",
            "glm-5.2-iq2xxs",
            "glm-5.3-q2kxl",
            "glm-5.3-flash-q2kxl",
            "diffusiongemma-26b-a4b-q4km",
            "wan2.1-t2v-1.3b-q8",
            "wan2.1-t2v-14b-q4km",
            "wan2.2-ti2v-5b-q8",
            "wan2.2-ti2v-5b-turbo-q8",
            "wan2.2-t2v-a14b-q4km",
            "wan2.2-i2v-a14b-q4km",
            "wan2.2-i2v-a14b-lightx2v-q4km",
        };

        Assert.Equal(expected, ModelCatalog.BuiltIn.Select(m => m.Id).ToArray());
    }

    [Fact]
    public void EveryEntryIsWellFormed()
    {
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (CatalogModel m in ModelCatalog.BuiltIn)
        {
            Assert.True(ids.Add(m.Id), $"duplicate id {m.Id}");
            Assert.Matches("^[a-z0-9.-]+$", m.Id);
            Assert.NotEmpty(m.DisplayName);
            Assert.NotEmpty(m.Files);
            Assert.Single(m.Files, f => f.Role == CatalogFileRole.Weights);
            Assert.False(m.Weights.Optional, $"{m.Id}: weights cannot be optional");
            foreach (CatalogFile f in m.Files)
            {
                if (m.SideloadOnly)
                {
                    Assert.Empty(f.Url);
                }
                else
                {
                    Assert.StartsWith("https://huggingface.co/", f.Url);
                    // A commit, never a branch (EveryDownloadIsPinnedToACommit).
                    Assert.Matches(@"/resolve/[0-9a-f]{12,40}/[^\s]+$", f.Url);
                }
                // A size read from a pointer file (~130 bytes) instead of the object is the
                // mistake this catches. Loose tokenizer files are genuinely small - MiniMax-H3's
                // tokenizer_config.json is 11 kB, a voice 8 kB - so they are held to a kilobyte instead, as is
                // the config.json that a safetensors drafter is read with.
                Assert.True(f.Bytes > (f.Role is CatalogFileRole.Tokenizer or CatalogFileRole.Voice || f.FileName == "config.json" ? 1_000 : 1_000_000),
                    $"{m.Id}/{f.FileName}: size {f.Bytes}");
                Assert.Matches("^[0-9a-f]{64}$", f.Sha256);
                Assert.False(f.FileName.Contains('/'), $"{m.Id}: file names are bare ({f.FileName})");
            }
            // Keep the recognized tiers narrow so a typo cannot silently expose an
            // entry on an unintended device class. 24, 32 and 48 are the desktop's: no
            // phone or tablet reaches them, so those entries stay off every one.
            Assert.Contains(m.MinDeviceMemoryGB, new[] { 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024 });
            // A later shard of a split GGUF is required and carries shard 1's gguf-split
            // name with its own number: the engine finds it beside shard 1 by that name.
            var shards = m.Files.Where(f => f.Role == CatalogFileRole.WeightsShard).ToList();
            if (shards.Count > 0)
            {
                Match first = Regex.Match(m.Weights.FileName, @"^(?<prefix>.+)-00001-of-(?<count>\d{5})\.gguf$");
                Assert.True(first.Success, $"{m.Id}: shards need a -00001-of-NNNNN.gguf first file");
                Assert.Equal(int.Parse(first.Groups["count"].Value), shards.Count + 1);
                for (int i = 0; i < shards.Count; i++)
                {
                    Assert.False(shards[i].Optional, $"{m.Id}: shard {i + 2} is optional");
                    Assert.Equal($"{first.Groups["prefix"].Value}-{i + 2:D5}-of-{first.Groups["count"].Value}.gguf",
                        shards[i].FileName);
                }
            }
            Assert.NotEmpty(m.License);
        }
    }

    /// <summary>
    /// Every Hugging Face URL of both catalogs (each model's files, companions and drafters, each LoRA plug-in's
    /// files, and the license pages shown before a download) names a commit, never a branch. A branch moves under
    /// the hash the catalog verifies: ggml-org re-uploaded the Gemma 4 E2B and E4B files on 2026-11-08 and
    /// 2026-11-12, and from then on a fresh install of those entries from <c>resolve/main</c> got other bytes and
    /// failed its sha256 check.
    /// </summary>
    [Fact]
    public void EveryDownloadIsPinnedToACommit()
    {
        var urls = new List<(string Owner, string Url)>();
        foreach (CatalogModel m in ModelCatalog.BuiltIn)
        {
            urls.AddRange(m.Files.Where(f => f.Url.Length > 0).Select(f => ($"{m.Id}/{f.FileName}", f.Url)));
            if (m.LicenseTerms is { } terms)
                urls.Add(($"{m.Id} license", terms.Url));
        }
        foreach (CatalogLora lora in LoraCatalog.BuiltIn)
        {
            urls.AddRange(lora.Files.Select(f => ($"lora {lora.Id}/{f.FileName}", f.Url)));
            if (lora.LicenseTerms is { } terms)
                urls.Add(($"lora {lora.Id} license", terms.Url));
        }

        // Both catalogs are walked: a phone entry's weights, a desktop entry's later shard, and a plug-in.
        Assert.Contains(urls, u => u.Owner == "gemma-4-e2b-q8/gemma-4-E2B-it-Q8_0.gguf");
        Assert.Contains(urls, u => u.Owner == "qwen3.8-flash-next-iq1m/Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf");
        Assert.Contains(urls, u => u.Owner.StartsWith("lora ", StringComparison.Ordinal));
        string[] unpinned = urls.Where(u => !IsPinnedHuggingFaceUrl(u.Url)).Select(u => $"{u.Owner}: {u.Url}").ToArray();
        Assert.True(unpinned.Length == 0, "not pinned to a commit:\n" + string.Join("\n", unpinned));
    }

    /// <summary>
    /// The catalog's source names no branch either, in a URL no entry lists today (a helper, a constant), where
    /// <see cref="EveryDownloadIsPinnedToACommit"/> cannot see it. An interpolated revision is checked there.
    /// </summary>
    [Fact]
    public void CatalogSourceNamesNoBranch()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "TensorSharp.slnx"))) directory = directory.Parent;
        Assert.NotNull(directory);
        string catalog = Path.Combine(directory!.FullName, "TensorAgent", "src", "TensorAgent.Core", "Catalog");
        string[] sources = Directory.GetFiles(catalog, "*.cs");
        Assert.Contains(sources, s => Path.GetFileName(s) == "ModelCatalog.cs");

        var unpinned = new List<string>();
        foreach (string source in sources)
        {
            foreach (Match m in Regex.Matches(File.ReadAllText(source), @"huggingface\.co/[^\s""]*?/(?:resolve|blob)/(?<rev>[^/\s""]+)/"))
            {
                string rev = m.Groups["rev"].Value;
                if (!rev.StartsWith('{') && !Regex.IsMatch(rev, "^[0-9a-f]{12,40}$"))
                    unpinned.Add($"{Path.GetFileName(source)}: {m.Value}");
            }
        }
        Assert.True(unpinned.Count == 0, "not pinned to a commit:\n" + string.Join("\n", unpinned));
    }

    [Theory]
    [InlineData("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/6938c58e698502037401a5f19f6905f2fb2f7dee/gemma-4-E2B-it-Q8_0.gguf", true)]
    [InlineData("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/6938c58e6985/gemma-4-E2B-it-Q8_0.gguf", true)]
    [InlineData("https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-IQ1_M/x.gguf", true)]
    [InlineData("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE", true)]
    [InlineData("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q8_0.gguf", false)]
    [InlineData("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE", false)]
    [InlineData("https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/refs%2Fpr%2F7/vae/x.safetensors", false)]
    [InlineData("https://huggingface.co/o/r/resolve/v1.0/x.gguf", false)]
    // A short id below 12 digits can become ambiguous as a repository grows; commit ids are lower-case hex.
    [InlineData("https://huggingface.co/o/r/resolve/6938c58e698/x.gguf", false)]
    [InlineData("https://huggingface.co/o/r/resolve/6938C58E698502037401A5F19F6905F2FB2F7DEE/x.gguf", false)]
    [InlineData("https://huggingface.co/o/r/resolve/6938c58e698502037401a5f19f6905f2fb2f7dee/", false)]
    [InlineData("https://example.com/o/r/resolve/6938c58e698502037401a5f19f6905f2fb2f7dee/x.gguf", false)]
    public void APinIsACommitNeverABranch(string url, bool pinned) => Assert.Equal(pinned, IsPinnedHuggingFaceUrl(url));

    /// <summary>A Hugging Face file URL at a commit: 12 to 40 lower-case hex digits, as a commit id is written.</summary>
    private static bool IsPinnedHuggingFaceUrl(string url) =>
        Regex.IsMatch(url, @"^https://huggingface\.co/[^/\s]+/[^/\s]+/(?:resolve|blob)/[0-9a-f]{12,40}/[^\s]+$");

    [Fact]
    public void ProjectorsAreDistinctFromWeights()
    {
        foreach (CatalogModel m in ModelCatalog.BuiltIn)
        {
            var names = m.Files.Select(f => f.FileName).ToList();
            Assert.Equal(names.Count, names.Distinct(StringComparer.OrdinalIgnoreCase).Count());
        }
    }

    /// <summary>
    /// What a device of a given size actually grants the app. A 12 GB iPhone gives
    /// about 8.5 GB with <c>com.apple.developer.kernel.increased-memory-limit</c>, and
    /// the fraction holds well enough across the range to gate a catalog with.
    /// </summary>
    private static double JetsamBudget(int deviceGB) => deviceGB * 1e9 * (8.5 / 12.0);

    /// <summary>
    /// The memory that is actually charged against the jetsam limit: ANONYMOUS memory
    /// only.
    ///
    /// <para>
    /// This used to be <c>Weights.Bytes + 0.5e9 + 2*projector</c>, on the stated premise
    /// that "Metal wires the mmap'd weights, so resident memory is roughly the GGUF".
    /// That premise is wrong, and measurably so. Weights are a file mapping, and Darwin
    /// charges mapped clean pages essentially nothing; ggml-metal wraps them with
    /// newBufferWithBytesNoCopy and the residency set does not fault them in. Measurements
    /// on this repo showed that treating the entire weights file as anonymous memory can
    /// overstate the charged footprint by roughly an order of magnitude.
    /// </para>
    ///
    /// <para>
    /// What IS anonymous: the KV cache (charged TWICE on Metal -- once for the host
    /// tensor and once for the Metal-side buffer, since the zero-copy wrap is refused for
    /// read-write tensors), the projector's dequantized copies (about twice its file),
    /// and the runtime plus graph scratch. 64 KiB/token is the per-token KV rate measured
    /// for Qwen3.5 9B and is used here as a conservative upper bound.
    /// </para>
    ///
    /// <para>
    /// The exception is a weights file the loader cannot map: Bonsai2's PTQ1_0 / PQ2_0
    /// packings are repacked losslessly to GGML Q2_0 at load, into anonymous memory that
    /// is about 29% / 6% larger than the file (<see cref="RepackedWeightBytes"/>).
    /// </para>
    /// </summary>
    private static double EstimatedAnonymous(CatalogModel model) =>
        0.5e9
        + model.ContextLength * 64.0 * 1024.0
        + (model.Projector is { Optional: false } p ? 2.0 * p.Bytes : 0)
        + RepackedWeightBytes(model);

    /// <summary>Anonymous memory the weights occupy when the loader repacks them instead
    /// of mapping the GGUF (zero for every mapped format).</summary>
    private static double RepackedWeightBytes(CatalogModel model) => model.Quantization switch
    {
        "PTQ1_0" => 1.29 * model.Weights.Bytes,
        "PQ2_0" => 1.06 * model.Weights.Bytes,
        _ => 0,
    };

    /// <summary>
    /// The other half, and the one the weights really answer to: they are not charged to
    /// jetsam, but they still have to be READABLE at a usable speed, which means the file
    /// has to fit the DEVICE's RAM alongside iOS rather than the app's jetsam budget.
    /// Past this line every token faults expert weights from flash. It is a performance
    /// bound, not a kill bound, which is why it is a separate number from
    /// <see cref="JetsamBudget"/> instead of folded into it.
    /// </summary>
    private static double WeightsResidencyCeiling(int deviceGB) => deviceGB * 1e9 * 0.87;

    [Fact]
    public void EveryTierStaysUnderTheJetsamBudgetOfTheSmallestDeviceItIsOfferedOn()
    {
        // Checking only the 12 GB tier let two entries through that could never load
        // on the tier they advertised: Gemma 4 E2B claimed 6 GB and needs 6.6, and
        // E4B Q4_K_XL claimed 8 and needs 6.8. A phone would have offered a five
        // gigabyte download and then been killed opening it — the worst outcome the
        // catalog can produce, because the user pays for it twice.
        foreach (CatalogModel m in ModelCatalog.BuiltIn.Where(m => !m.IsImageGenerator))
        {
            double anonymous = EstimatedAnonymous(m);
            double budget = JetsamBudget(m.MinDeviceMemoryGB);
            Assert.True(anonymous < budget,
                $"{m.Id} is offered at {m.MinDeviceMemoryGB} GB, which grants about "
                + $"{budget / 1e9:F1} GB, but charges about {anonymous / 1e9:F1} GB of anonymous memory");

            // Every shard counts (the first file alone is a split GGUF's metadata), less only
            // what the entry declares the engine pages from disk on demand.
            double ceiling = WeightsResidencyCeiling(m.MinDeviceMemoryGB);
            Assert.True(m.ResidentWeightsBytes < ceiling,
                $"{m.Id} is offered at {m.MinDeviceMemoryGB} GB but its resident weights are "
                + $"{m.ResidentWeightsBytes / 1e9:F1} GB, past the {ceiling / 1e9:F1} GB that device can "
                + "hold; it would fault every token from flash");
        }
    }

    [Fact]
    public void EveryModelADeviceIsOfferedFitsThatDevice()
    {
        // The other direction: whatever ForDevice hands back must fit the device that
        // asked, for every size a real iPhone comes in.
        foreach (int deviceGB in new[] { 6, 8, 12, 16 })
        {
            foreach (CatalogModel m in ModelCatalog.ForDevice(deviceGB).Where(m => !m.IsImageGenerator))
            {
                Assert.True(EstimatedAnonymous(m) < JetsamBudget(deviceGB),
                    $"a {deviceGB} GB device is offered {m.Id}, which charges about "
                    + $"{EstimatedAnonymous(m) / 1e9:F1} GB against a {JetsamBudget(deviceGB) / 1e9:F1} GB budget");
                Assert.True(m.ResidentWeightsBytes < WeightsResidencyCeiling(deviceGB),
                    $"a {deviceGB} GB device is offered {m.Id}, whose {m.ResidentWeightsBytes / 1e9:F1} GB of "
                    + $"weights exceed the {WeightsResidencyCeiling(deviceGB) / 1e9:F1} GB it can hold");
            }
        }
    }

    private static readonly string[] DesktopOnly =
    {
        "qwen3.8-27b-iq3xxs",
        "muse-glimmer-1.5-30b-q4k",
        "muse-glimmer-30b-q4kxl",
        "qwen4-35b-a3b-q4kxl",
        "mistral-5-nano-95b-a7b-iq2xxs",
        "qwen3.8-flash-next-gsq-q2-0",
        "qwen3.8-flash-next-q2kxl",
        "qwen3.8-flash-next-iq1m",
        "qwen-image-2.1-q4km",
        "qwen-image-2.1-turbo-q5ks",
        "qwen-image-2.1-turbo-q8-0",
        "minimax-h3-fl2va-q4k",
        "minimax-h3-image-q4km",
        "minimax-h3-image-q8-0",
    };

    [Fact]
    public void DeviceTiersHideTheCatalogBelowTwelveGbAndHoldBonsai2ForSixteenGb()
    {
        Assert.Empty(ModelCatalog.ForDevice(8));
        // Bonsai 2 27B is the one 16 GB entry: its repacked weights do not fit a 12 GB phone.
        Assert.Equal(
            ModelCatalog.BuiltIn.Where(m => m.MinDeviceMemoryGB <= 12).Select(m => m.Id),
            ModelCatalog.ForDevice(12).Select(m => m.Id));
        Assert.Equal(
            ModelCatalog.BuiltIn.Where(m => m.MinDeviceMemoryGB <= 16).Select(m => m.Id),
            ModelCatalog.ForDevice(16).Select(m => m.Id));
    }

    /// <summary>
    /// Qwen3.8 27B, Muse-Glimmer 30B and 1.5 30B, and Qwen-Image 2.1 are offered only where a Mac's
    /// memory exists (no iPhone or iPad reaches 24 GB): the chat models from 32 GB,
    /// the image model and its 4-bit Turbo from 24, the 8-bit Turbo from 32. See <see cref="EachDesktopEntryFitsItsTierBesideMacOS"/>
    /// for the measurements behind each number.
    /// </summary>
    [Theory]
    [InlineData("qwen3.8-27b-iq3xxs", 32)]
    [InlineData("muse-glimmer-1.5-30b-q4k", 32)]
    [InlineData("muse-glimmer-30b-q4kxl", 32)]
    [InlineData("qwen-image-2.1-q4km", 24)]
    [InlineData("qwen-image-2.1-turbo-q5ks", 24)]
    [InlineData("qwen-image-2.1-turbo-q8-0", 32)]
    [InlineData("minimax-h3-fl2va-q4k", 32)]
    [InlineData("minimax-h3-image-q4km", 32)]
    [InlineData("minimax-h3-image-q8-0", 48)]
    [InlineData("qwen3.8-flash-next-gsq-q2-0", 48)]
    [InlineData("qwen3.8-flash-next-q2kxl", 48)]
    [InlineData("qwen3.8-flash-next-iq1m", 32)]
    [InlineData("qwen4-35b-a3b-q4kxl", 48)]
    [InlineData("mistral-5-nano-95b-a7b-iq2xxs", 48)]
    public void TheDesktopTiersHoldTheModelsNoPhoneCanRunWell(string id, int tier)
    {
        CatalogModel model = Assert.IsType<CatalogModel>(ModelCatalog.Find(id));
        Assert.Equal(tier, model.MinDeviceMemoryGB);
        Assert.Contains(id, DesktopOnly);
        Assert.DoesNotContain(ModelCatalog.ForDevice(16), m => m.Id == id);
        Assert.Contains(ModelCatalog.ForDevice(tier), m => m.Id == id);
        Assert.Contains(ModelCatalog.ForDevice(48), m => m.Id == id);
        if (tier > 24)
            Assert.DoesNotContain(ModelCatalog.ForDevice(24), m => m.Id == id);
        if (tier > 32)
            Assert.DoesNotContain(ModelCatalog.ForDevice(32), m => m.Id == id);
    }

    /// <summary>
    /// Paging weights from disk is a property of one architecture's engine, not a way to
    /// fit any big file: only a mixture of experts on a desktop tier may declare it, and
    /// never for the whole file.
    /// </summary>
    [Fact]
    public void OnlyADesktopMixtureOfExpertsDeclaresWeightsPagedFromDisk()
    {
        var approved = new Dictionary<string, int>
        {
            ["qwen3.8-flash-next-gsq-q2-0"] = 48,
            ["qwen3.8-flash-next-q2kxl"] = 48,
            ["qwen3.8-flash-next-iq1m"] = 32,
            ["qwen4-35b-a3b-q4kxl"] = 48,
        };
        foreach (CatalogModel m in ModelCatalog.BuiltIn.Where(m => m.WeightsPagedFromDiskBytes != 0))
        {
            Assert.Equal(CatalogArchitectureKind.MixtureOfExperts, m.Kind);
            Assert.True(approved.TryGetValue(m.Id, out int tier), $"{m.Id} has no approved paging tier");
            Assert.Equal(tier, m.MinDeviceMemoryGB);
            Assert.InRange(m.WeightsPagedFromDiskBytes, 1, m.WeightsBytes - 1);
        }
        Assert.Equal(approved.Keys.OrderBy(id => id),
            ModelCatalog.BuiltIn.Where(m => m.WeightsPagedFromDiskBytes != 0).Select(m => m.Id).OrderBy(id => id));
    }

    /// <summary>The residency checks read every shard: a split file that declares nothing paged
    /// is held to its whole size, not to its 11 MB first file.</summary>
    [Fact]
    public void ASplitEntryIsHeldToAllItsShards()
    {
        CatalogModel paged = ModelCatalog.Find("qwen3.8-flash-next-q2kxl")!;
        CatalogModel undeclared = paged with { WeightsPagedFromDiskBytes = 0 };
        Assert.Equal(79_580_752_666, undeclared.ResidentWeightsBytes);
        Assert.True(undeclared.ResidentWeightsBytes > WeightsResidencyCeiling(undeclared.MinDeviceMemoryGB));
        Assert.True(paged.ResidentWeightsBytes < WeightsResidencyCeiling(paged.MinDeviceMemoryGB));
    }

    [Fact]
    public void ADesktopIsOfferedEverythingASmallerDeviceIs()
    {
        foreach (int tier in new[] { 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024 })
            Assert.All(ModelCatalog.ForDevice(tier), model => Assert.Contains(model, ModelCatalog.ForDevice(1024)));
        Assert.Equal(ModelCatalog.BuiltIn.Select(m => m.Id), ModelCatalog.ForDevice(1024).Select(m => m.Id));
    }

    /// <summary>
    /// What each desktop entry needs, MEASURED in the Mac app from 2026-09-30 (Apple M5 Pro,
    /// 48 GB, ggml_metal): the mapped files the model reads while it works, and the app's
    /// footprint at its highest. A Mac has no jetsam to kill the app, so nothing else in
    /// this file checks a desktop entry; but a dense model reads every weight for every
    /// token, and once the weights cannot stay resident beside the app and macOS, every
    /// token pages them back in from disk.
    /// </summary>
    private static readonly Dictionary<string, (double ResidentFilesGB, double FootprintGB, string How)> MeasuredOnAMac = new()
    {
        // Measured 2026-11-05 in the Debug Mac app: the weights plus the DFlash2 drafter, and
        // phys_footprint_peak (`footprint -p`) after chat-e2e.py's seven scenarios. The entry it
        // replaced, UD-Q4_K_XL with no drafter, measured (17.56, 8.8) on 2026-09-30.
        ["qwen3.8-27b-iq3xxs"] = (12.08, 9.89, "chat-e2e.py's seven scenarios with the projector and drafter, LeanCaches"),
        // Measured 2026-12-21, both routes: the mapped weights beside 5.96 GB where ggml's Q4_K products read them (Macs
        // before M5), or 21 GB of footprint with the packed copies in it and no file read (M5). The larger sum is held here.
        ["muse-glimmer-1.5-30b-q4k"] = (15.69, 5.96, "chat-e2e.py's seven scenarios with the projector and drafter, LeanCaches"),
        ["muse-glimmer-30b-q4kxl"] = (15.88, 10.9, "chat-e2e.py's seven scenarios with the projector, LeanCaches"),
        // The DiT stays mapped through the denoise; the text encoder is released first.
        ["qwen-image-2.1-q4km"] = (4.19, 14.3, "an edit at 1248x832, 40 steps (the CLI's peak footprint)"),
        // Unsloth files, measured 2026-10-18, two fresh-process edits at 1248x832, 8 steps,
        // /usr/bin/time -l. Upper bounds rounded up from both runs: Q5_K_S 14.427/14.423 GB,
        // Q8_0 14.401/15.134 GB. The 8-bit file's extra resident weights move it up a tier.
        ["qwen-image-2.1-turbo-q5ks"] = (4.50, 14.43, "an edit at 1248x832, 8 steps (maximum CLI peak footprint of two runs)"),
        ["qwen-image-2.1-turbo-q8-0"] = (7.64, 15.14, "an edit at 1248x832, 8 steps (maximum CLI peak footprint of two runs)"),
        // The largest stage is the 18.2 GB text encoder: the denoiser and the VAEs kept from the
        // previous clip are taken off the device before it runs (on ggml_metal each of them releases
        // after its phase on the diffusion runtime's video pipeline), and wired
        // memory peaked at 20 GB with the decode (denoiser + video VAE) on top of the system's.
        // A photo (keyframe or reference) is what takes the footprint to its highest: the
        // video VAE's encoder converts its kernels to F32 in managed memory.
        ["minimax-h3-fl2va-q4k"] = (18.22, 2.24, "chat-e2e.py's MiniMax-H3 video scenarios in the Mac app, 22 frames, 20 steps"),
        // MiniMax-H3-Image: the files are the largest phase's device residency, its weights and its working memory
        // as the pipeline plans them (LargestGpuPhaseOnAMac): for Q4_K_M the text encoder (18.22 GB + 0.64 GB; the
        // pipeline releases it before the denoise wherever the GPU's working set cannot hold both), for Q8_0 the
        // denoise at 2048x2048 (22.03 GB + 3.09 GB measured on Metal by stage S4). Footprints: Q4_K_M measured
        // 2026-11-19 through AgentAppHost (eng/validation/TensorAgentHost, CoreCLR, /usr/bin/time -l) over three turns
        // of /api/chat, a 2048x2048 picture, a pDMD picture and a masked pDMD edit (the edit's reference copies are the
        // peak), every component resident on the 48 GB Mac (39.2 GB wired at the peak); Q8_0 the CLI's peak footprint
        // over a 2048x2048 picture on the same Mac (the bf16 verification's run m3).
        ["minimax-h3-image-q4km"] = (18.86, 4.38, "a 2048x2048 picture, a pDMD picture and a masked pDMD edit through AgentAppHost's /api/chat, phys_footprint_peak"),
        ["minimax-h3-image-q8-0"] = (25.12, 1.43, "a 2048x2048 picture in the CLI, peak footprint"),
        // Measured 2026-10-01 in the Debug Mac app: the files are what stays resident (the dense
        // half and the 15 layers' experts the engine keeps on the GPU); the rest is read from the
        // SSD (CatalogModel.WeightsPagedFromDiskBytes). The footprint is phys_footprint_peak over
        // the warm-up of the 7.2k-token agent prompt and chat-e2e.py's six text scenarios, with the publisher's
        // upload of October; the present one keeps 0.4 GB more resident.
        ["qwen3.8-flash-next-q2kxl"] = (18.73, 7.31, "chat-e2e.py's text scenarios in the Mac app, phys_footprint_peak"),
        // Measured 2026-11-08 in the Debug Mac app with the DFlash2 drafter: phys_footprint_peak 31-33 GB over
        // chat-e2e.py's text scenarios (fact, follow, newchat, long, think, tool) in three runs, less the 24.1-26.0 GB
        // of expert slots the engine copies into Metal memory, which are counted as resident weights with the dense ones.
        ["qwen3.8-flash-next-gsq-q2-0"] = (29.65, 7.0, "chat-e2e.py's text scenarios in the Mac app, phys_footprint_peak less the expert slots"),
        // Measured 2026-12-04 in the Debug Mac app: the files are the trunk (shard 1), which loading prefaults and Metal
        // keeps resident; the n-gram table (shard 2) is read row by row from the mapping. phys_footprint_peak over
        // chat-e2e.py's seven scenarios with the projector, on the app's default q4_0 cache.
        ["qwen4-35b-a3b-q4kxl"] = (24.72, 5.53, "chat-e2e.py's seven scenarios with the projector in the Mac app, phys_footprint_peak"),
        // Measured 2026-12-29 through AgentAppHost (eng/validation/TensorAgentHost, CoreCLR, /usr/bin/time -l), the larger of
        // two runs (2.81 and 2.88 GB): the files are the weights, the projector and the drafter, all of them mapped.
        ["mistral-5-nano-95b-a7b-iq2xxs"] = (31.26, 2.88, "chat-e2e.py's seven scenarios with the projector and drafter through AgentAppHost, LeanCaches"),
    };

    // IQ1_M's 32 GB tier was validated on Windows with 16 GB CUDA VRAM and SSD paging.
    // It has no measured Mac footprint; do not present the Windows evidence as Mac data.
    private static readonly string[] ValidatedOnWindowsOnly = { "qwen3.8-flash-next-iq1m" };

    [Fact]
    public void DesktopValidationScopesCoverEachEntryWithoutInventingMacMeasurements()
    {
        Assert.Empty(MeasuredOnAMac.Keys.Intersect(ValidatedOnWindowsOnly));
        Assert.Equal(DesktopOnly.OrderBy(id => id),
            MeasuredOnAMac.Keys.Concat(ValidatedOnWindowsOnly).OrderBy(id => id));
        Assert.All(ValidatedOnWindowsOnly, id => Assert.True(ModelCatalog.Find(id)!.Experimental));
    }

    /// <summary>What macOS and the rest of a desktop keep for themselves.</summary>
    private const double MacOsGB = 5.0;

    /// <summary>
    /// A diffusion entry's largest phase on the GPU (weights and working memory, in GB), where the pipeline plans its
    /// phases against Metal's recommended working set rather than the memory beside macOS. The working set is what
    /// decides its tier when it is the tighter bound: Q8_0's 25.1 GB denoise fits beside a 32 GB Mac's macOS by the
    /// count above but not into its 22.9 GB working set.
    /// </summary>
    private static readonly Dictionary<string, double> LargestGpuPhaseOnAMac = new()
    {
        ["minimax-h3-image-q4km"] = 18.86,
        ["minimax-h3-image-q8-0"] = 25.12,
    };

    /// <summary>Metal's recommended working set by tier, GB: two thirds of the memory up to 32 GB (22,906.5 MB as
    /// ggml-metal reports it on 32 GB Apple Silicon; not measured here), and the 48 GB M5 Pro's measured 40,200.9 MB.</summary>
    private static double MetalWorkingSetGB(int tier) => tier switch
    {
        <= 32 => tier * 1.073741824 * 2 / 3,
        48 => 40.2009,
        _ => tier * 1.073741824 * 0.75,
    };

    /// <summary>
    /// The n-gram table each Mac-measured entry that pages weights reads a few rows of per token, so none of it has to
    /// stay cached: Qwen3.8 Flash Next's 28.8 GB table and Qwen4's 11.5 GB one (shard 2 of every Qwen4 GGUF, which pages
    /// nothing else).
    /// </summary>
    private static readonly Dictionary<string, long> NgramTableBytes = new()
    {
        ["qwen3.8-flash-next-gsq-q2-0"] = 28_800_138_240,
        ["qwen3.8-flash-next-q2kxl"] = 28_800_138_240,
        ["qwen4-35b-a3b-q4kxl"] = 11_520_258_240,
    };

    [Fact]
    public void EachDesktopEntryFitsItsTierBesideMacOS()
    {
        Assert.Equal(DesktopOnly.Except(ValidatedOnWindowsOnly).OrderBy(id => id), MeasuredOnAMac.Keys.OrderBy(id => id));
        int[] tiers = { 6, 8, 12, 16, 24, 32, 48 };
        foreach ((string id, (double files, double footprint, string how)) in MeasuredOnAMac)
        {
            CatalogModel model = ModelCatalog.Find(id)!;
            double need = files + footprint + MacOsGB;
            if (model.WeightsPagedFromDiskBytes > 0)
            {
                // An entry that pages weights from disk is held to its resident part, and what is
                // left must still cache a third of the experts it pages (a token reads few rows
                // of the n-gram table, so that part is left out). The next tier down is not
                // checked the usual way: a smaller Mac would have to page nearly everything.
                Assert.Equal(model.ResidentWeightsBytes / 1e9, files, 2);
                Assert.True(need <= model.MinDeviceMemoryGB,
                    $"{id} needs about {need:F1} GB resident ({how}) but is offered from {model.MinDeviceMemoryGB} GB");
                Assert.True(NgramTableBytes.TryGetValue(id, out long table), $"{id} names no n-gram table");
                double pagedExperts = (model.WeightsPagedFromDiskBytes - table) / 1e9;
                Assert.True(model.MinDeviceMemoryGB - need >= pagedExperts / 3,
                    $"{id} leaves {model.MinDeviceMemoryGB - need:F1} GB of page cache for {pagedExperts:F1} GB of paged experts");
                Assert.Equal(tiers.Max(), model.MinDeviceMemoryGB);
                continue;
            }
            Assert.True(need <= model.MinDeviceMemoryGB,
                $"{id} needs about {need:F1} GB ({how}) but is offered from {model.MinDeviceMemoryGB} GB");
            // And not offered higher than it needs: the next tier down must really be too small.
            int below = tiers.Where(t => t < model.MinDeviceMemoryGB).DefaultIfEmpty(0).Max();
            if (LargestGpuPhaseOnAMac.TryGetValue(id, out double phase))
            {
                Assert.True(phase <= MetalWorkingSetGB(model.MinDeviceMemoryGB),
                    $"{id}'s largest phase, {phase:F1} GB, is past the {model.MinDeviceMemoryGB} GB tier's GPU working set");
                Assert.True(need > below || phase > MetalWorkingSetGB(below),
                    $"{id} needs about {need:F1} GB ({how}) and {phase:F1} GB of GPU working set, which the {below} GB tier already holds");
                continue;
            }
            Assert.True(need > below,
                $"{id} needs about {need:F1} GB ({how}), which the {below} GB tier already holds");
        }
    }

    /// <summary>
    /// Every chat entry has room on a desktop for TensorAgent's shared prompt (~7.2k tokens
    /// of tools, skills and instructions), a reply and a conversation. Eighteen entries said
    /// 8,192 -- a phone's budget -- and on a Mac that left about a thousand tokens beside the
    /// shared prompt, so every follow-up compacted the conversation away. The window is the
    /// documented rule (<see cref="CatalogModel.DesktopContextLength"/>), checked here
    /// against each entry's stated K/V cost; the phone's <see cref="CatalogModel.ContextLength"/>
    /// and the jetsam tests above are unchanged.
    /// </summary>
    [Fact]
    public void EveryChatEntryHasRoomForTheSharedPromptAndAConversationOnTheDesktop()
    {
        foreach (CatalogModel m in ModelCatalog.BuiltIn.Where(m => m.Kind != CatalogArchitectureKind.Diffusion))
        {
            Assert.True(m.DesktopContextLength >= CatalogModel.MinimumDesktopChatContext,
                $"{m.Id} gets a {m.DesktopContextLength}-token window on a desktop; the shared prompt, a reply "
                + $"and a conversation need {CatalogModel.MinimumDesktopChatContext}");
            Assert.True(m.DesktopContextLength >= m.ContextLength, $"{m.Id}: a desktop never gets less than a phone");
            if (m.ContextLength >= CatalogModel.DesktopChatContextTarget)
                continue;

            Assert.True(m.KvBytesPerToken > 0, $"{m.Id} must state its K/V bytes per token to be given a desktop window");
            Assert.True(m.DesktopContextLength <= CatalogModel.DesktopChatContextTarget);
            Assert.Equal(0, m.DesktopContextLength % 4096);
            // Half of what the tier has beside the weights, the dequantized projector and the
            // system holds the whole window's K/V twice (host tensor and device mirror).
            double spare = m.MinDeviceMemoryGB * 1e9 - m.ResidentWeightsBytes
                - 2.0 * (m.Projector?.Bytes ?? 0) - MacOsGB * 1e9;
            Assert.True(2.0 * m.KvBytesPerToken * m.DesktopContextLength <= spare / 2,
                $"{m.Id}: {m.DesktopContextLength} tokens of K/V do not fit its {m.MinDeviceMemoryGB} GB tier");
        }

        // Where the tier, not the target, decides -- each worked in the entry's comment.
        Assert.Equal(16384, ModelCatalog.Find("gemma-4-e4b-iq4xs")!.DesktopContextLength);
        Assert.Equal(20480, ModelCatalog.Find("gemma-4-31b-q4-0")!.DesktopContextLength);
        Assert.Equal(28672, ModelCatalog.Find("qwen3.6-27b-q4km")!.DesktopContextLength);
        Assert.Equal(16384, ModelCatalog.Find("mistral-small-3.1-24b-q4km")!.DesktopContextLength);
        Assert.Equal(32768, ModelCatalog.Find("gemma-4-e2b-q8")!.DesktopContextLength);
        Assert.Equal(32768, ModelCatalog.Find("nemotron-h-8b-q4km")!.DesktopContextLength);
        // A diffusion entry's prompt carries no shared agent prompt, and its window is its own.
        CatalogModel diffusion = ModelCatalog.Find("diffusiongemma-26b-a4b-q4km")!;
        Assert.Equal(diffusion.ContextLength, diffusion.DesktopContextLength);
    }

    [Fact]
    public void TheDesktopChatEntriesUseThePinnedArtifacts()
    {
        // config/qwen3.8-27b-metal-dflash2.json's three files, pinned at the same revisions.
        CatalogModel qwen = ModelCatalog.Find("qwen3.8-27b-iq3xxs")!;
        Assert.Equal(CatalogFamily.Qwen38, qwen.Family);
        Assert.Equal("Qwen3.8-27B-UD-IQ3_XXS.gguf", qwen.Weights.FileName);
        Assert.Equal(10_934_860_704, qwen.Weights.Bytes);
        Assert.Equal("c0b7c3038681ed2e3040456c1dd45f9858b6c2290bed172c70388a94874f3eee", qwen.Weights.Sha256);
        Assert.Contains("/resolve/4ca720788d1e01f1bff70c033e0d0028fd02e502/", qwen.Weights.Url);
        CatalogFile projector = Assert.IsType<CatalogFile>(qwen.Projector);
        Assert.True(projector.Optional);
        Assert.Equal(931_146_432, projector.Bytes);
        Assert.Equal("83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53", projector.Sha256);
        Assert.Contains("/resolve/4ca720788d1e01f1bff70c033e0d0028fd02e502/mmproj-BF16.gguf", projector.Url);
        CatalogFile draft = Assert.Single(qwen.Files, f => f.Role == CatalogFileRole.Draft);
        Assert.Equal("Qwen3.8-27B-DFlash2-Q4_K_M.gguf", draft.FileName);
        Assert.Equal(1_143_006_816, draft.Bytes);
        Assert.Equal("1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd", draft.Sha256);
        Assert.Equal(new CatalogDraftTuning("ggml_metal", 7, 0f), qwen.DraftTuning);

        CatalogModel muse = ModelCatalog.Find("muse-glimmer-30b-q4kxl")!;
        Assert.Equal(CatalogFamily.MuseGlimmer, muse.Family);
        Assert.Equal("Muse-Glimmer-30B-UD-Q4_K_XL.gguf", muse.Weights.FileName);
        Assert.Equal(15_878_222_368, muse.Weights.Bytes);
        Assert.Equal("82bece304887a313ece08400bc030f6066c7bff5b906b0cd40308ec8a409fd38", muse.Weights.Sha256);
        Assert.True(muse.Projector is { Optional: true });
        Assert.True(Assert.Single(muse.Files, f => f.Role == CatalogFileRole.Draft).Optional);
        Assert.True(Assert.Single(qwen.Files, f => f.Role == CatalogFileRole.Draft).Optional);
    }

    [Fact]
    public void DeepSeek1214UsesTheSamePinnedArtifactsAsTheEnginePreset()
    {
        CatalogModel model = Assert.Single(ModelCatalog.BuiltIn, entry => entry.Family == CatalogFamily.DeepSeek41);
        Assert.Equal("deepseek-v4.1-flash-1214-q2kxl", model.Id);
        Assert.Equal("UD-Q2_K_XL", model.Quantization);
        Assert.True(model.Modalities.HasFlag(CatalogModalities.Image));
        Assert.True(model.Experimental);
        Assert.Equal(512, model.MinDeviceMemoryGB);
        Assert.Equal(7, model.WeightFiles.Count());
        Assert.All(model.WeightFiles, file => Assert.False(file.Optional));
        Assert.Equal("DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf", model.Weights.FileName);
        Assert.True(model.Projector is { FileName: "mmproj-BF16.gguf", Optional: true });
        CatalogFile draft = Assert.Single(model.Files, file => file.Role == CatalogFileRole.Draft);
        Assert.Equal("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", draft.FileName);
        Assert.True(draft.Optional);

        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "TensorSharp.slnx")))
            directory = directory.Parent;
        Assert.NotNull(directory);
        using JsonDocument receipt = JsonDocument.Parse(File.ReadAllText(
            Path.Combine(directory.FullName, "config", "regression", "source-pins.json")));
        JsonElement source = Assert.Single(receipt.RootElement.GetProperty("repositories").EnumerateArray(),
            entry => entry.GetProperty("config").GetString() == "config/deepseek-v4.1-flash.json");
        string repository = source.GetProperty("repository").GetString()!;
        string revision = source.GetProperty("revision").GetString()!;
        JsonElement files = source.GetProperty("files");
        Assert.Equal(9, model.Files.Count);
        Assert.Equal(files.GetArrayLength(), model.Files.Count);
        foreach (JsonElement artifact in files.EnumerateArray())
        {
            string path = artifact.GetProperty("path").GetString()!;
            CatalogFile file = Assert.Single(model.Files, file => file.FileName == Path.GetFileName(path));
            Assert.Equal($"https://huggingface.co/{repository}/resolve/{revision}/{path}", file.Url);
            Assert.Equal(artifact.GetProperty("size_bytes").GetInt64(), file.Bytes);
            Assert.Equal(artifact.GetProperty("sha256").GetString(), file.Sha256);
        }

        const string retiredId = "deepseek-v4.1-flash-engramq5-q2k";
        Assert.Null(ModelCatalog.Find(retiredId));
        Assert.True(ModelCatalog.IsRetired(retiredId));
        Assert.Equal(model.Id, ModelCatalog.Successors[retiredId]);
    }

    /// <summary>
    /// A draft tuning is measured with the entry's own draft file and applied only while that
    /// file speculates, so an entry without one has nothing to apply it to. The values must
    /// also be ones the engine accepts: <see cref="SpeculationOptions.FromEnvironment"/> drops
    /// an out-of-range window or gate without a word, which would run the defaults.
    /// </summary>
    [Fact]
    public void EveryDraftTuningHasTheDraftFileItWasMeasuredWithAndValuesTheEngineAccepts()
    {
        CatalogModel[] tuned = ModelCatalog.BuiltIn.Where(m => m.DraftTuning is not null).ToArray();
        Assert.Equal(new[] { "qwen3.8-27b-iq3xxs" }, tuned.Select(m => m.Id));
        foreach (CatalogModel m in tuned)
        {
            Assert.Contains(m.Files, f => f.Role == CatalogFileRole.Draft);
            Assert.InRange(m.DraftTuning!.MaxDraftTokens, 1, SpeculationOptions.MaxAllowedDraftTokens);
            Assert.InRange(m.DraftTuning.MinDraftProb, 0f, 1f);
            // By the name the server gives a loaded model's backend, or it would never apply.
            Assert.Contains(m.DraftTuning.Backend, new[] { "ggml_metal", "ggml_cuda", "ggml_vulkan", "ggml_cpu", "mlx", "cuda", "cpu" });
        }
    }

    [Theory]
    [InlineData(11_560_000_000L, 12)]
    [InlineData(12_000_000_000L, 12)]
    [InlineData(8_100_000_000L, 8)]
    [InlineData(7_700_000_000L, 8)]
    [InlineData(16_700_000_000L, 16)]
    [InlineData(5_800_000_000L, 6)]
    public void MemoryTierRoundsToTheMarketingNumber(long bytes, int tier)
    {
        Assert.Equal(tier, ModelCatalog.DeviceMemoryTier(bytes));
    }

    /// <summary>
    /// A weights file sitting loose in the models directory is swept too.
    ///
    /// <para>
    /// The directory holds one sub-folder per catalog id and nothing else, so a file
    /// directly inside it belongs to no entry by construction. It gets there when
    /// weights are pushed onto the device by hand and land beside the per-model folders
    /// instead of inside one — and it is worse off than an orphaned directory, because
    /// the Models list is built from catalog entries: a stray file has no row, no size
    /// attributed to any model, and no delete button, while being several gigabytes.
    /// </para>
    /// <para>
    /// The other half is that a real model's files are NOT strays. They live one level
    /// down, so enumerating only the top level must not reach them.
    /// </para>
    /// </summary>
    [Fact]
    public void ASweepAlsoRemovesAWeightsFileLeftLooseInTheModelsDirectory()
    {
        string root = Path.Combine(Path.GetTempPath(), "ta-stray-" + Guid.NewGuid().ToString("n"));
        try
        {
            var store = new ModelStore(root);
            CatalogModel offered = ModelCatalog.ForDevice(12)[0];

            Directory.CreateDirectory(Path.Combine(root, offered.Id));
            File.WriteAllBytes(Path.Combine(root, offered.Id, "weights.gguf"), new byte[4096]);
            File.WriteAllBytes(Path.Combine(root, "gemma-4-12b-it-UD-IQ2_M.gguf"), new byte[1024]);
            File.WriteAllBytes(Path.Combine(root, "mmproj-F16.gguf"), new byte[512]);

            long freed = store.SweepOrphanedModels();

            Assert.Equal(1536, freed);
            Assert.False(File.Exists(Path.Combine(root, "gemma-4-12b-it-UD-IQ2_M.gguf")));
            Assert.False(File.Exists(Path.Combine(root, "mmproj-F16.gguf")));
            Assert.True(File.Exists(Path.Combine(root, offered.Id, "weights.gguf")),
                "the sweep reached inside a model's own directory and deleted its weights");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>
    /// Weights left behind when an entry changes which file it points at.
    ///
    /// <para>
    /// The id carries the quantization, so re-pointing Gemma 4 12B from UD-IQ3_XXS to
    /// UD-IQ2_M renames its directory and orphans the old one -- 4.6 GB with no row in
    /// the Models list and therefore no way for the user to remove it. An entry gated
    /// to a bigger device is NOT an orphan, which is the half that would be a data-loss
    /// bug: an iPad-only model's weights must survive a sweep run on a phone.
    /// </para>
    /// </summary>
    [Fact]
    public void ASweepRemovesWeightsNoEntryClaimsAndKeepsTheOnesThatAreMerelyGatedOff()
    {
        string root = Path.Combine(Path.GetTempPath(), "ta-sweep-" + Guid.NewGuid().ToString("n"));
        try
        {
            var store = new ModelStore(root);
            CatalogModel offered = ModelCatalog.ForDevice(12)[0];
            CatalogModel gatedOff = offered with
            {
                Id = "synthetic-16gb-entry",
                MinDeviceMemoryGB = 16,
            };
            CatalogModel[] wholeCatalog = { offered, gatedOff };

            foreach (string id in new[] { offered.Id, gatedOff.Id, "gemma-4-12b-iq3xxs" })
            {
                Directory.CreateDirectory(Path.Combine(root, id));
                File.WriteAllBytes(Path.Combine(root, id, "weights.gguf"), new byte[2048]);
            }

            long freed = store.SweepOrphanedModels(wholeCatalog);

            Assert.Equal(2048, freed);
            Assert.True(Directory.Exists(Path.Combine(root, offered.Id)));
            Assert.True(Directory.Exists(Path.Combine(root, gatedOff.Id)),
                "a sweep on a phone deleted the weights of a model only an iPad is offered");
            Assert.False(Directory.Exists(Path.Combine(root, "gemma-4-12b-iq3xxs")));
        }
        finally
        {
            try { Directory.Delete(root, true); } catch { }
        }
    }

    /// <summary>
    /// What a build OLDER than the catalog that installed a model finds: a folder its own
    /// catalog has never listed.
    ///
    /// <para>
    /// On a Mac the Debug and Release builds share one models directory. A Release build
    /// from 2026-09-30, launched after the Debug build had installed the five desktop
    /// entries added later that day, treated every id it did not know as retired and
    /// deleted all five. An unknown id is kept now; only a retired one is reclaimed.
    /// </para>
    /// </summary>
    [Fact]
    public void ASweepByAnOlderBuildKeepsTheModelsANewerBuildInstalled()
    {
        string root = Path.Combine(Path.GetTempPath(), "ta-skew-" + Guid.NewGuid().ToString("n"));
        try
        {
            // The catalog as it was before the desktop entries existed.
            CatalogModel[] older = ModelCatalog.BuiltIn.Where(m => !DesktopOnly.Contains(m.Id)).ToArray();
            var store = new ModelStore(root, catalog: older);
            foreach (string id in DesktopOnly.Append("gemma-4-12b-iq3xxs"))
            {
                Directory.CreateDirectory(Path.Combine(root, id));
                File.WriteAllBytes(Path.Combine(root, id, "weights.gguf"), new byte[1024]);
            }

            long freed = store.SweepOrphanedModels();

            Assert.Equal(1024, freed);
            foreach (string id in DesktopOnly)
                Assert.True(Directory.Exists(Path.Combine(root, id)), $"a build older than {id} deleted its weights");
            Assert.False(Directory.Exists(Path.Combine(root, "gemma-4-12b-iq3xxs")));
        }
        finally
        {
            try { Directory.Delete(root, true); } catch { }
        }
    }

    /// <summary>
    /// Every id the catalog has ever shipped, built-in or retired. It only grows: a new
    /// entry's id is added here, and an id that leaves <see cref="ModelCatalog.BuiltIn"/>
    /// stays here and must move to <see cref="ModelCatalog.Retired"/>.
    /// </summary>
    private static readonly string[] Shipped =
    {
        "ltx-2.5-distilled-q4km",
        "gemma-4-e2b-q8",
        "gemma-4-e4b-q8",
        "gemma-4-e4b-q4kxl",
        "gemma-4-e4b-iq4xs",
        "gemma-4-12b-q4kxl",
        "gemma-4-12b-iq3xxs",
        "gemma-4-12b-iq2m",
        "gemma-4-26b-a4b-iq2xxs",
        "gpt-oss-20b-q8",
        "bonsai-8b-q1-0",
        "bonsai-27b-q1-0",
        "bonsai-2-27b-ptq1-0",
        "qwen3.5-9b-q4kxl",
        "qwen3.5-9b-iq4xs",
        "qwen3.6-35b-a3b-iq1m",
        "qwen3.8-27b-iq2xxs",
        "qwen3.8-27b-iq1s",
        "qwen3.8-27b-q4kxl",
        "qwen3.8-27b-iq3xxs",
        "muse-glimmer-1.5-30b-q4k",
        "muse-glimmer-30b-q4kxl",
        "qwen-image-edit-2511-q2k",
        "qwen-image-2.1-q4km",
        "minimax-h3-fl2va-q4k",
        "minimax-h3-ref2va-q4k",
        "qwen3.8-flash-next-gsq-q2-0",
        "qwen3.8-flash-next-q2kxl",
        "qwen3.8-flash-next-iq1m",
        "qwen-image-2.1-turbo-adq4k",
        "qwen-image-2.1-turbo-q8",
        "gemma-4-26b-a4b-qat-q4kxl",
        "gemma-4-31b-q4-0",
        "qwen3.5-35b-a3b-q4km",
        "qwen3.6-35b-a3b-q4km",
        "qwen3.6-27b-q4km",
        "gpt-oss-20b-mxfp4",
        "nemotron-h-8b-q4km",
        "nemotron-h-47b-q4km",
        "nemotron-3-nano-omni-30b-a3b-q4kxl",
        "nemotron-3.5-lightning-30b-a3b-mxfp4",
        "mistral-small-3.1-24b-q4km",
        "hy-mt2-1.8b-q4km",
        "deepseek-v4.1-flash-1214-q2kxl",
        "deepseek-v4.1-flash-engramq5-q2k",
        "glm-5.2-iq2xxs",
        "glm-5.3-q2kxl",
        "glm-5.3-flash-q2kxl",
        "diffusiongemma-26b-a4b-q4km",
        "wan2.1-t2v-1.3b-q8",
        "wan2.1-t2v-14b-q4km",
        "wan2.2-ti2v-5b-q8",
        "wan2.2-ti2v-5b-turbo-q8",
        "wan2.2-t2v-a14b-q4km",
        "wan2.2-i2v-a14b-q4km",
        "wan2.2-i2v-a14b-lightx2v-q4km",
        "ltx-2.5-distilled-q4kxl",
        "qwen-image-2.1-turbo-q5ks",
        "qwen-image-2.1-turbo-q8-0",
        // Added 2026-11-16.
        "lfm3-1.7b-q4km",
        "lfm3-omni-2b-q4km",
        "minimax-h3-image-q4km",
        "minimax-h3-image-q8-0",
        // Added 2026-12-04.
        "qwen4-35b-a3b-q4kxl",
        "sophon-realtime-4b-flash-q8-0",
        // Added 2026-12-29.
        "mistral-5-nano-95b-a7b-iq2xxs",
        "sophon-realtime-v2-29b-q4km",
    };

    /// <summary>
    /// The launch sweep reclaims only <see cref="ModelCatalog.Retired"/> ids
    /// (<see cref="ASweepByAnOlderBuildKeepsTheModelsANewerBuildInstalled"/>), so an entry
    /// that simply vanished from the catalog would leave its gigabytes on every device
    /// that installed it, with no row in the Models list to delete them from. Both
    /// directions are checked: an id that left without being retired, and an entry added
    /// without being recorded here.
    /// </summary>
    [Fact]
    public void EveryIdTheCatalogHasShippedIsBuiltInOrRetired()
    {
        string[] current = ModelCatalog.BuiltIn.Select(m => m.Id).ToArray();
        Assert.Empty(current.Intersect(ModelCatalog.Retired, StringComparer.OrdinalIgnoreCase));
        Assert.Equal(ModelCatalog.Retired.Count, ModelCatalog.Retired.Distinct(StringComparer.OrdinalIgnoreCase).Count());
        foreach (string id in ModelCatalog.Retired)
            Assert.Matches("^[a-z0-9.-]+$", id);

        var listed = new HashSet<string>(current.Concat(ModelCatalog.Retired), StringComparer.OrdinalIgnoreCase);
        string[] vanished = Shipped.Where(id => !listed.Contains(id)).ToArray();
        Assert.True(vanished.Length == 0,
            $"{string.Join(", ", vanished)} left ModelCatalog.BuiltIn without moving to ModelCatalog.Retired; "
            + "no launch would ever reclaim the weights installed under that name");
        string[] unrecorded = listed.Where(id => !Shipped.Contains(id, StringComparer.OrdinalIgnoreCase)).ToArray();
        Assert.True(unrecorded.Length == 0,
            $"{string.Join(", ", unrecorded)} is not in CatalogTests.Shipped; add every new entry's id there");
        Assert.True(ModelCatalog.IsRetired("GEMMA-4-12B-IQ3XXS"));
        Assert.True(ModelCatalog.IsRetired("gemma-4-12b-iq2m"));
    }

    /// <summary>
    /// A successor receives what the sweep would otherwise delete from a retired folder
    /// (<see cref="ModelStore.SweepOrphanedModels"/>), so it must be an entry this catalog
    /// offers, of the same family, and never an id a build could retire in turn.
    /// </summary>
    [Fact]
    public void EverySuccessorIsABuiltInEntryThatReplacedARetiredOne()
    {
        foreach ((string retired, string successor) in ModelCatalog.Successors)
        {
            Assert.True(ModelCatalog.IsRetired(retired), $"{retired} has a successor but is not retired");
            CatalogModel? entry = ModelCatalog.Find(successor);
            Assert.True(entry is not null, $"{retired}'s successor {successor} is not a built-in entry");
            Assert.False(ModelCatalog.IsRetired(successor));
        }
        Assert.Equal(CatalogFamily.Ltx25, ModelCatalog.Find(ModelCatalog.Successors["ltx-2.5-distilled-q4km"])!.Family);
        Assert.All(new[] { "qwen-image-2.1-turbo-adq4k", "qwen-image-2.1-turbo-q8" },
            id => Assert.Equal(QwenImageVariant.Turbo, ModelCatalog.Find(ModelCatalog.Successors[id])!.ImageVariant));
    }

    [Fact]
    public void FindIsCaseInsensitive()
    {
        Assert.NotNull(ModelCatalog.Find("GEMMA-4-E4B-IQ4XS"));
        Assert.Null(ModelCatalog.Find("nope"));
    }
}
