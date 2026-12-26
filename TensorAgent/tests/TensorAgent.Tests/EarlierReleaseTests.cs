// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Security.Cryptography;
using TensorAgent.Core.Catalog;
using TensorAgent.Core.Downloads;
using TensorAgent.Core.Hosting;

namespace TensorAgent.Tests;

/// <summary>
/// An entry that moves to a newer upload of its files must not take a working installation away: gigabytes of weights
/// would be fetched again for a tokenizer correction, and a draft head stored under another name would just stop
/// speculating, with nothing on screen to say so (<see cref="CatalogFile.Earlier"/>).
/// </summary>
public sealed class EarlierReleaseTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "tensoragent-earlier-" + Guid.NewGuid().ToString("N"));
    private readonly RangeServer _weights = new(Body(4096, 1));
    private readonly RangeServer _draft = new(Body(3000, 2));
    private readonly CatalogModel _model;
    private readonly ModelStore _store;

    private static readonly CatalogEarlierRelease OldWeights = new("model.gguf", 5000);
    private static readonly CatalogEarlierRelease OldDraft = new("old-draft.gguf", 2500);

    public EarlierReleaseTests()
    {
        _model = ModelCatalog.Find("gemma-4-e2b-q8")! with
        {
            Id = "moved",
            Files = new[]
            {
                File(CatalogFileRole.Weights, "model.gguf", _weights, OldWeights, optional: false),
                File(CatalogFileRole.Draft, "new-draft.gguf", _draft, OldDraft, optional: true),
            },
        };
        _store = new ModelStore(_root, catalog: new[] { _model });
        Directory.CreateDirectory(_store.DirectoryFor(_model));
    }

    public void Dispose()
    {
        _weights.Dispose();
        _draft.Dispose();
        try { Directory.Delete(_root, true); } catch (Exception) { /* scratch */ }
    }

    private static byte[] Body(int size, int seed)
    {
        var bytes = new byte[size];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    private static CatalogFile File(CatalogFileRole role, string name, RangeServer server, CatalogEarlierRelease earlier, bool optional) =>
        new(role, name, server.Url, server.Body.Length, Convert.ToHexStringLower(SHA256.HashData(server.Body)), optional)
        {
            Earlier = new[] { earlier },
        };

    private string Put(string name, long bytes)
    {
        string path = Path.Combine(_store.DirectoryFor(_model), name);
        System.IO.File.WriteAllBytes(path, new byte[bytes]);
        return path;
    }

    private CatalogFile Draft => _model.Files.Single(f => f.Role == CatalogFileRole.Draft);

    [Fact]
    public void AnInstalledEarlierReleaseServesAndIsNotFetchedAgain()
    {
        Assert.Equal(_model.TotalBytes, _store.RemainingBytes(_model));

        string weights = Put(OldWeights.FileName, OldWeights.Bytes);
        string draft = Put(OldDraft.FileName, OldDraft.Bytes);

        Assert.Equal(InstallState.Installed, _store.StateOf(_model));
        Assert.Equal(weights, _store.WeightsPath(_model));
        Assert.Equal(draft, _store.CompanionPath(_model, CatalogFileRole.Draft));
        Assert.Equal(0, _store.RemainingBytes(_model));
        // The Models page asks this way whether there is a newer draft to offer.
        Assert.False(_store.IsFileInstalled(_model, Draft));
        Assert.Equal(Draft.Bytes, _store.RemainingBytes(_model, new[] { CatalogFileRole.Draft }));
    }

    /// <summary>Size is what the store calls complete, for an earlier release as for the current one.</summary>
    [Fact]
    public void ATruncatedEarlierReleaseDoesNotServe()
    {
        Put(OldWeights.FileName, OldWeights.Bytes - 1);
        Put(OldDraft.FileName, OldDraft.Bytes - 1);

        Assert.Equal(InstallState.Partial, _store.StateOf(_model));
        Assert.Null(_store.WeightsPath(_model));
        Assert.Null(_store.CompanionPath(_model, CatalogFileRole.Draft));
        Assert.Equal(_model.TotalBytes, _store.RemainingBytes(_model));
    }

    [Fact]
    public void TheCurrentReleaseIsTakenWhenBothAreThere()
    {
        Put(OldDraft.FileName, OldDraft.Bytes);
        string current = Put(Draft.FileName, Draft.Bytes);
        Assert.Equal(current, _store.CompanionPath(_model, CatalogFileRole.Draft));
        Assert.True(_store.IsFileInstalled(_model, Draft));
    }

    [Fact]
    public async Task AskingForTheDraftFetchesTheCurrentOneAloneAndRemovesTheReplacedOne()
    {
        string weights = Put(OldWeights.FileName, OldWeights.Bytes);
        string replaced = Put(OldDraft.FileName, OldDraft.Bytes);
        string leftover = ResumableDownloader.PartPath(replaced);
        await System.IO.File.WriteAllBytesAsync(leftover, new byte[10]);

        await _store.DownloadAsync(_model, null, CancellationToken.None, new[] { CatalogFileRole.Draft });

        Assert.Equal(_draft.Body, await System.IO.File.ReadAllBytesAsync(_store.CompanionPath(_model, CatalogFileRole.Draft)!));
        Assert.False(System.IO.File.Exists(replaced));
        Assert.False(System.IO.File.Exists(leftover));
        Assert.Equal(0, _weights.Requests);
        Assert.Equal(OldWeights.Bytes, new FileInfo(weights).Length);
        Assert.Equal(InstallState.Installed, _store.StateOf(_model));
    }

    /// <summary>The weights keep their name, so what an earlier build had fetched of them may be of the earlier release: it is not
    /// counted as had, and the download starts over. The draft's name is new, and its partial file is its own.</summary>
    [Fact]
    public async Task APartialFileOfAnEarlierReleaseUnderTheSameNameIsStartedOver()
    {
        string weights = _store.PathFor(_model, _model.Weights), draft = _store.PathFor(_model, Draft);
        await System.IO.File.WriteAllBytesAsync(ResumableDownloader.PartPath(weights), new byte[1000]);
        await System.IO.File.WriteAllBytesAsync(ResumableDownloader.PartPath(draft), _draft.Body[..700]);
        Assert.Equal((true, false), (_model.Weights.ReplacesSameName, Draft.ReplacesSameName));
        Assert.Equal(_weights.Body.Length + _draft.Body.Length - 700, _store.RemainingBytes(_model, includeOptional: true));

        await _store.DownloadAsync(_model, null, CancellationToken.None, new[] { CatalogFileRole.Draft });

        Assert.Equal(("", "bytes=700-"), (Assert.Single(_weights.RangeHeaders), Assert.Single(_draft.RangeHeaders)));
        Assert.Equal(_weights.Body, await System.IO.File.ReadAllBytesAsync(weights));
        Assert.Equal(_draft.Body, await System.IO.File.ReadAllBytesAsync(draft));
        Assert.Equal(new[] { "model.gguf", "new-draft.gguf" },
            Directory.EnumerateFiles(_store.DirectoryFor(_model)).Select(Path.GetFileName).Order());
    }

    /// <summary>The replaced draft is the one that speculates until the new one is whole.</summary>
    [Fact]
    public async Task AFailedDownloadLeavesTheEarlierReleaseInUse()
    {
        Put(OldWeights.FileName, OldWeights.Bytes);
        string earlier = Put(OldDraft.FileName, OldDraft.Bytes);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            _store.DownloadAsync(_model, null, cancelled.Token, new[] { CatalogFileRole.Draft }));

        Assert.Equal(earlier, _store.CompanionPath(_model, CatalogFileRole.Draft));
    }

    /// <summary>For the download that could not delete a file the running engine had open.</summary>
    [Fact]
    public void TheLaunchSweepTakesAReplacedReleaseAndNothingElse()
    {
        string weights = Put(OldWeights.FileName, OldWeights.Bytes);
        string earlier = Put(OldDraft.FileName, OldDraft.Bytes);
        string foreign = Put("notes.txt", 7);

        Assert.Equal(0, _store.SweepOrphanedModels(new[] { _model }, Array.Empty<string>()));
        Assert.True(System.IO.File.Exists(earlier));

        string current = Put(Draft.FileName, Draft.Bytes);
        Assert.Equal(OldDraft.Bytes, _store.SweepOrphanedModels(new[] { _model }, Array.Empty<string>()));
        Assert.False(System.IO.File.Exists(earlier));
        Assert.All(new[] { weights, foreign, current }, path => Assert.True(System.IO.File.Exists(path)));
    }

    /// <summary>A draft downloaded beside a running engine must not switch the draft that engine speculates with to
    /// n-gram the next time the speculation setting is touched.</summary>
    [Fact]
    public void TheEngineGoesOnWithTheDraftItLoadedWhenANewerOneReplacesTheFile()
    {
        string folder = _store.DirectoryFor(_model);
        string old = Path.Combine(folder, OldDraft.FileName), current = Path.Combine(folder, Draft.FileName);

        Assert.True(AgentAppHost.IsLoadedDraftOf(_model, current, current));
        Assert.True(AgentAppHost.IsLoadedDraftOf(_model, old, current));
        Assert.False(AgentAppHost.IsLoadedDraftOf(_model, Path.Combine(folder, "other.gguf"), current));
        Assert.False(AgentAppHost.IsLoadedDraftOf(_model, Path.Combine(_root, "elsewhere", OldDraft.FileName), current));
        Assert.False(AgentAppHost.IsLoadedDraftOf(_model, old, null));
        Assert.False(AgentAppHost.IsLoadedDraftOf(_model, null, current));
        Assert.False(AgentAppHost.IsLoadedDraftOf(null, old, current));
    }

    /// <summary>The names and sizes the catalog lists: a required file keeps its name, by which the engine and
    /// <see cref="ModelStore.WeightsPath"/> find it. An earlier release that has the current one's size too serves as it does
    /// (Qwen4's weights), and is listed for its partial files.</summary>
    [Fact]
    public void TheCatalogListsEarlierReleasesTheStoreCanFind()
    {
        int listed = 0;
        foreach (CatalogModel model in ModelCatalog.BuiltIn)
        {
            foreach (CatalogFile file in model.Files)
            {
                foreach (CatalogEarlierRelease earlier in file.Earlier)
                {
                    listed++;
                    string what = $"{model.Id}/{earlier.FileName}";
                    Assert.True(earlier.Bytes > 0, what);
                    Assert.True(file.Optional || earlier.FileName == file.FileName, $"{what}: a required file keeps its name");
                    Assert.DoesNotContain(model.Files, other => !ReferenceEquals(other, file) && other.FileName == earlier.FileName);
                }
            }
        }
        // Gemma 4 E2B's weights and projector, and Qwen4's trunk and draft.
        Assert.Equal(4, listed);
    }
}
