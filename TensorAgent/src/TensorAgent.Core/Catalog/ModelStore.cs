// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Buffers;
using System.Security.Cryptography;
using TensorAgent.Core.Downloads;
using TensorAgent.Core.Interop;
using TensorAgent.Core.Localization;

namespace TensorAgent.Core.Catalog;

/// <summary>Where a catalog entry stands on this device.</summary>
public enum InstallState
{
    /// <summary>Nothing of it is on disk.</summary>
    NotInstalled,
    /// <summary>Some required files are missing or partial.</summary>
    Partial,
    /// <summary>Every required file is present at its expected size, or in an earlier release that still serves.</summary>
    Installed,
}

/// <summary>Progress of a whole entry's download (several files).</summary>
/// <param name="FileName">The file being transferred now.</param>
/// <param name="FileIndex">1-based index of that file among the files this download
/// completes, the linked ones first.</param>
/// <param name="FileCount">How many files this download completes, by transfer or by link.</param>
/// <param name="BytesReceived">Bytes on disk across all files of the entry.</param>
/// <param name="TotalBytes">Bytes the entry needs in total.</param>
/// <param name="BytesPerSecond">Current rate.</param>
/// <param name="Phase">"downloading" or "verifying".</param>
public readonly record struct ModelDownloadProgress(
    string FileName, int FileIndex, int FileCount, long BytesReceived, long TotalBytes, double BytesPerSecond, string Phase)
{
    public double Fraction => TotalBytes > 0 ? Math.Min(1.0, (double)BytesReceived / TotalBytes) : 0;
    public TimeSpan? Eta => BytesPerSecond > 1 ? TimeSpan.FromSeconds((TotalBytes - BytesReceived) / BytesPerSecond) : null;
}

/// <summary>
/// The on-device model library: one folder per catalog entry under a root the app chooses
/// (Application Support, excluded from iCloud backup by the app's platform hook), files
/// stored under their catalog names so the engine's companion discovery (a projector
/// beside its model, a VAE beside its DiT) works unchanged.
///
/// <para>
/// A file that two entries list is stored once. The unified MiniMax-H3 entry contains both
/// 11.4 GB denoisers plus their 24.0 GB of shared companions -- the text encoder, video and
/// audio VAEs and tokenizer files -- for about 46.8 GB total. The denoisers are alternate
/// generation weights, so the model keeps only the active one resident. Each entry has every
/// file in its own folder under its own name, which is what keeps companion discovery,
/// <see cref="Delete"/> and the orphan sweep consistent.
/// </para>
/// </summary>
public sealed class ModelStore
{
    private readonly ResumableDownloader _downloader;
    private readonly IReadOnlyList<CatalogModel> _catalog;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private string _root;

    /// <summary>Root directory holding one sub-folder per catalog entry.</summary>
    public string Root => Volatile.Read(ref _root);

    /// <summary>Called for every file the store creates, so a platform can mark it (e.g. as
    /// excluded from backup). Best effort; exceptions are swallowed.</summary>
    public Action<string>? OnFileCreated { get; set; }

    /// <summary>
    /// Makes the hard link through which an entry takes a file another entry already holds:
    /// <see cref="HardLinks.Create"/>. Replaced only by tests, to fail the way a file system
    /// without hard links does.
    /// </summary>
    internal Action<string, string> CreateHardLink { get; init; } = HardLinks.Create;

    /// <summary>
    /// The license acceptances a download of an entry with <see cref="CatalogModel.LicenseTerms"/> is checked
    /// against (<see cref="DownloadAsync"/>). Null keeps none: such an entry then never downloads, which is the
    /// safe way for a store nobody gave the user's answers to be wrong. Entries without terms are unaffected.
    /// </summary>
    public LicenseAcceptanceStore? Licenses { get; init; }

    /// <summary>Whether <paramref name="model"/> declares terms that have not been accepted (at their current
    /// revision): its download is refused until they are.</summary>
    public bool NeedsLicenseAcceptance(CatalogModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return model.LicenseTerms is not null && !(Licenses?.IsAccepted(model) ?? false);
    }

    /// <summary>Refuse, before anything is fetched or linked, a download whose license terms are not accepted.</summary>
    /// <exception cref="LicenseAcceptanceRequiredException">They are not.</exception>
    public void EnsureLicenseAccepted(CatalogModel model)
    {
        if (NeedsLicenseAcceptance(model))
            throw new LicenseAcceptanceRequiredException(model);
    }

    /// <param name="root">Directory holding one sub-folder per catalog entry.</param>
    /// <param name="downloader">Fetches the files; a default one when null.</param>
    /// <param name="catalog">
    /// The entries a download may link a shared file from and whose folders the orphan
    /// sweep keeps; <see cref="ModelCatalog.BuiltIn"/> when null. The whole catalog, not
    /// <see cref="ModelCatalog.ForDevice"/>, for the reason <see cref="SweepOrphanedModels"/>
    /// gives.
    /// </param>
    public ModelStore(string root, ResumableDownloader? downloader = null, IReadOnlyList<CatalogModel>? catalog = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(root);
        _root = Path.GetFullPath(root);
        Directory.CreateDirectory(Root);
        _downloader = downloader ?? new ResumableDownloader();
        _catalog = catalog ?? ModelCatalog.BuiltIn;
    }

    /// <summary>
    /// Switch the library once downloads/imports are idle. The caller can persist the
    /// setting after the destination is checked and before the live root changes.
    /// Existing model files stay in their current directory.
    /// </summary>
    internal void ChangeRoot(string absoluteRoot, Action? beforeChange = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(absoluteRoot);
        if (string.Equals(Root, absoluteRoot,
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            beforeChange?.Invoke();
            return;
        }

        if (!_gate.Wait(0))
            throw new InvalidOperationException(Loc.T("settings.storage.modelCache.busy"));
        try
        {
            Directory.CreateDirectory(absoluteRoot);
            string probe = Path.Combine(absoluteRoot, ".tensoragent-write-test-" + Guid.NewGuid().ToString("N"));
            using (var stream = new FileStream(probe, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                bufferSize: 1, FileOptions.DeleteOnClose))
            {
                stream.WriteByte(0);
            }

            beforeChange?.Invoke();
            Volatile.Write(ref _root, absoluteRoot);
        }
        finally
        {
            _gate.Release();
        }
    }

    public string DirectoryFor(CatalogModel model) => Path.Combine(Root, model.Id);

    public string PathFor(CatalogModel model, CatalogFile file) => Path.Combine(DirectoryFor(model), file.FileName);

    /// <summary>Path of the loadable weights, or null when not installed.</summary>
    public string? WeightsPath(CatalogModel model)
    {
        string directory = DirectoryFor(model);
        return StateOf(model, directory) == InstallState.Installed ? InstalledWeights(model, directory)![0] : null;
    }

    /// <summary>
    /// The weight files on disk that make the entry's model, the one the engine is pointed at first: the current release's, else
    /// the first earlier set that is there in whole (<see cref="CatalogModel.EarlierWeights"/>), else null.
    /// </summary>
    public static IReadOnlyList<string>? InstalledWeights(CatalogModel model, string directory)
    {
        string?[] current = model.WeightFiles.Select(file => InstalledPath(directory, file)).ToArray();
        if (Array.IndexOf(current, null) < 0)
            return current!;
        foreach (CatalogEarlierRelease[] shards in model.EarlierWeights)
        {
            if (shards.All(shard => IsComplete(Path.Combine(directory, shard.FileName), shard.Bytes)))
                return shards.Select(shard => Path.Combine(directory, shard.FileName)).ToArray();
        }
        return null;
    }

    private static bool IsWeights(CatalogFile file) => file.Role is CatalogFileRole.Weights or CatalogFileRole.WeightsShard;

    /// <summary>Path of an installed optional/required companion by role, or null. A role of several files (a drafter published as
    /// safetensors, which the engine reads with the config.json beside it) counts once all of them are there; the path is the first's.</summary>
    public string? CompanionPath(CatalogModel model, CatalogFileRole role) => InstalledCompanion(DirectoryFor(model), model, role);

    internal static string? InstalledCompanion(string directory, CatalogModel model, CatalogFileRole role)
    {
        string?[] files = model.Files.Where(f => f.Role == role).Select(file => InstalledPath(directory, file)).ToArray();
        return files.Length > 0 && Array.IndexOf(files, null) < 0 ? files[0] : null;
    }

    /// <summary>
    /// The complete file on disk that serves as <paramref name="file"/>: the release the catalog names, else an
    /// earlier one (<see cref="CatalogFile.Earlier"/>), else null.
    /// </summary>
    public string? InstalledPath(CatalogModel model, CatalogFile file) => InstalledPath(DirectoryFor(model), file);

    internal static string? InstalledPath(string directory, CatalogFile file)
    {
        string path = Path.Combine(directory, file.FileName);
        if (IsComplete(path, file))
            return path;
        foreach (CatalogEarlierRelease earlier in file.Earlier)
        {
            path = Path.Combine(directory, earlier.FileName);
            if (IsComplete(path, earlier.Bytes))
                return path;
        }
        return null;
    }

    public InstallState StateOf(CatalogModel model) => StateOf(model, DirectoryFor(model));

    private static InstallState StateOf(CatalogModel model, string directory)
    {
        bool weights = InstalledWeights(model, directory) is not null, any = weights, all = true;
        foreach (CatalogFile file in model.Files)
        {
            if (file.Optional || weights && IsWeights(file))
                continue;
            bool present = InstalledPath(directory, file) is not null;
            any |= present;
            all &= present;
        }
        if (all) return InstallState.Installed;
        if (any || Directory.Exists(directory) && Directory.EnumerateFileSystemEntries(directory).Any())
            return InstallState.Partial;
        return InstallState.NotInstalled;
    }

    /// <summary>Whether the release the catalog names is complete on disk. An earlier one does not count here.</summary>
    public bool IsFileInstalled(CatalogModel model, CatalogFile file) => IsComplete(PathFor(model, file), file);

    /// <summary>
    /// Whether a download of the entry has to get <paramref name="file"/>. A required file that is installed in any
    /// release stays as it is, because the download may be for a companion alone; an optional file is part of a
    /// download because it was asked for, so it is brought to the current release.
    /// </summary>
    private static bool NeedsTransfer(CatalogModel model, string directory, CatalogFile file) => file.Optional
        ? !IsComplete(Path.Combine(directory, file.FileName), file)
        : InstalledPath(directory, file) is null && !(IsWeights(file) && InstalledWeights(model, directory) is not null);

    /// <summary>Bytes on disk for the entry, including partial files.</summary>
    public long InstalledBytes(CatalogModel model)
    {
        string dir = DirectoryFor(model);
        if (!Directory.Exists(dir))
            return 0;
        long total = 0;
        foreach (string f in Directory.EnumerateFiles(dir))
            total += new FileInfo(f).Length;
        return total;
    }

    /// <summary>
    /// Bytes still to transfer for the given files (required ones by default). A file that
    /// another entry already holds complete is not counted, because the download links it
    /// rather than fetching it: with one MiniMax-H3 entry installed, the other is an 11.4 GB
    /// download, not 35 GB. <see cref="CatalogModel.TotalBytes"/> stays the entry's own size.
    /// </summary>
    public long RemainingBytes(CatalogModel model, bool includeOptional = false) =>
        RemainingBytes(model, file => !file.Optional || includeOptional);

    /// <summary>Bytes to fetch for the same required and explicitly chosen optional
    /// files as <see cref="DownloadAsync"/>, including resumable and shared copies.</summary>
    public long RemainingBytes(CatalogModel model, IReadOnlyCollection<CatalogFileRole> optionalRoles) =>
        RemainingBytes(model, file => !file.Optional || optionalRoles.Contains(file.Role));

    private long RemainingBytes(CatalogModel model, Func<CatalogFile, bool> include)
    {
        string root = Root;
        string directory = Path.Combine(root, model.Id);
        long remaining = 0;
        foreach (CatalogFile file in model.Files)
        {
            if (!include(file))
                continue;
            if (!NeedsTransfer(model, directory, file) || SharedCopy(model, file, root) is not null)
                continue;
            long have = ResumableDownloader.ResumableBytes(Path.Combine(directory, file.FileName), file.Sha256, model.ReplacesSameName(file));
            remaining += Math.Max(0, file.Bytes - have);
        }
        return remaining;
    }

    /// <summary>
    /// Download every required file (and the optional ones named in
    /// <paramref name="optionalRoles"/>) that is not already complete. Files are fetched one
    /// after another - a phone's link is the bottleneck, not the server - and each is
    /// verified against its SHA-256 before it is renamed into place. A file that another
    /// entry already holds complete is linked from that copy, before the first transfer
    /// starts, instead of being fetched (see <see cref="TryLinkSharedCopy"/>).
    /// </summary>
    public async Task DownloadAsync(
        CatalogModel model,
        IProgress<ModelDownloadProgress>? progress,
        CancellationToken ct,
        IReadOnlyCollection<CatalogFileRole>? optionalRoles = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!model.IsAvailable) throw new NotSupportedException(model.UnavailableReason);
        if (model.SideloadOnly)
        {
            throw new InvalidOperationException(
                Loc.T("host.models.noDownloadUrl", ("model", model.DisplayName), ("file", model.Weights.FileName)));
        }
        // Every download of an entry passes here -- the Models page's, the HTTP route's, a resume -- so this is
        // where its license terms are enforced, before a byte is fetched or a shared copy linked.
        EnsureLicenseAccepted(model);
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            string directory = DirectoryFor(model);
            Directory.CreateDirectory(directory);
            var wanted = model.Files
                .Where(f => !f.Optional || (optionalRoles?.Contains(f.Role) ?? false))
                .ToList();
            long total = wanted.Sum(f => f.Bytes);
            long doneBefore = 0;
            var pending = new List<CatalogFile>();
            foreach (CatalogFile file in wanted)
            {
                if (NeedsTransfer(model, directory, file))
                    pending.Add(file);
                else
                    doneBefore += file.Bytes;
            }

            // Every link is made before the first transfer starts, not as each file's turn
            // comes. A MiniMax-H3 entry lists its 11.4 GB denoiser first -- an hour at
            // 25 Mbit/s -- and with the links waiting behind it, deleting the entry that
            // held the shared copies during that hour meant fetching all 24 GB of them
            // again. Linked first, the progress also starts from what is already here, so
            // the time left it implies is the denoiser's, not that of a 35 GB download.
            var transfers = new List<CatalogFile>(pending.Count);
            int completed = 0;
            foreach (CatalogFile file in pending)
            {
                string path = PathFor(model, file);
                if (!TryLinkSharedCopy(model, file, path))
                {
                    transfers.Add(file);
                    continue;
                }
                // Nothing to transfer: the whole file arrives at once.
                doneBefore += file.Bytes;
                progress?.Report(new ModelDownloadProgress(
                    file.FileName, ++completed, pending.Count, doneBefore, total, 0, "downloading"));
                Notify(path);
                RemoveReplacedReleases(directory, file);
            }

            foreach (CatalogFile file in transfers)
            {
                string path = PathFor(model, file);
                long baseBytes = doneBefore;
                int index = ++completed;
                var fileProgress = new Progress<DownloadProgress>(p =>
                    progress?.Report(new ModelDownloadProgress(
                        file.FileName, index, pending.Count, baseBytes + p.BytesReceived, total, p.BytesPerSecond, p.Phase)));
                await _downloader.DownloadAsync(file.Url, path, file.Bytes, file.Sha256, fileProgress, ct, model.ReplacesSameName(file))
                    .ConfigureAwait(false);
                doneBefore += file.Bytes;
                Notify(path);
                RemoveReplacedReleases(directory, file);
            }
            RemoveReplacedWeights(model, directory);
            progress?.Report(new ModelDownloadProgress(string.Empty, pending.Count, pending.Count, total, total, 0, "downloading"));
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Delete what earlier releases of <paramref name="file"/> left under other names once the current release is
    /// complete. The Models list shows entries, not files, so a replaced draft head would otherwise keep its space
    /// until the whole model is deleted. A file the running engine still has open may refuse to go (Windows); the
    /// launch sweep, which runs before anything is loaded, takes it then.
    /// </summary>
    /// <returns>Bytes freed.</returns>
    private static long RemoveReplacedReleases(string directory, CatalogFile file)
    {
        if (file.Earlier.Count == 0 || !IsComplete(Path.Combine(directory, file.FileName), file))
            return 0;
        long freed = 0;
        foreach (CatalogEarlierRelease earlier in file.Earlier)
        {
            if (string.Equals(earlier.FileName, file.FileName, StringComparison.OrdinalIgnoreCase))
                continue;
            freed += RemoveReplaced(Path.Combine(directory, earlier.FileName), file.FileName);
        }
        return freed;
    }

    /// <summary>The same for the shards of an earlier set (<see cref="CatalogModel.EarlierWeights"/>), once every shard of the
    /// current release is complete: until then the earlier ones, or what is left of them, stay.</summary>
    /// <returns>Bytes freed.</returns>
    private static long RemoveReplacedWeights(CatalogModel model, string directory)
    {
        if (model.EarlierWeights.Count == 0 || !model.WeightFiles.All(file => IsComplete(Path.Combine(directory, file.FileName), file)))
            return 0;
        var current = new HashSet<string>(model.Files.Select(file => file.FileName), StringComparer.OrdinalIgnoreCase);
        return model.EarlierWeights.SelectMany(shards => shards).Select(shard => shard.FileName).Distinct(StringComparer.OrdinalIgnoreCase)
            .Where(name => !current.Contains(name))
            .Sum(name => RemoveReplaced(Path.Combine(directory, name), model.Weights.FileName));
    }

    private static long RemoveReplaced(string replaced, string by)
    {
        long freed = 0;
        foreach (string path in new[] { replaced, ResumableDownloader.PartPath(replaced), ResumableDownloader.PartNotePath(replaced) })
        {
            try
            {
                if (!File.Exists(path))
                    continue;
                long bytes = new FileInfo(path).Length;
                File.Delete(path);
                freed += bytes;
                Console.WriteLine($"TensorAgent: removed {Path.GetFileName(path)}, which {by} replaced");
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                Console.WriteLine($"TensorAgent: could not remove the replaced {path}: {ex.Message}");
            }
        }
        return freed;
    }

    /// <summary>
    /// Import the exact local artifact described by a sideload-only catalog card.
    /// Bytes are copied to a same-directory staging file, checked for both length and
    /// SHA-256, and only then atomically replace the loadable destination. A wrong pick,
    /// cancellation, or read error therefore cannot damage a previously imported model.
    /// </summary>
    public async Task ImportAsync(
        CatalogModel model,
        Stream source,
        IProgress<long>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(source);
        if (!model.IsAvailable) throw new NotSupportedException(model.UnavailableReason);
        if (!model.SideloadOnly)
            throw new InvalidOperationException(Loc.T("host.models.notImported", ("model", model.DisplayName)));
        if (!source.CanRead)
            throw new ArgumentException(Loc.T("host.import.unreadable"), nameof(source));

        CatalogFile weights = model.Weights;

        await _gate.WaitAsync(ct).ConfigureAwait(false);
        byte[]? buffer = null;
        string? staging = null;
        try
        {
            string directory = DirectoryFor(model);
            string destination = Path.Combine(directory, weights.FileName);
            staging = destination + ".import-" + Guid.NewGuid().ToString("N");
            buffer = ArrayPool<byte>.Shared.Rent(1024 * 1024);
            Directory.CreateDirectory(directory);
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            long copied = 0;
            await using (var target = new FileStream(
                staging, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                bufferSize: 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                while (true)
                {
                    int read = await source.ReadAsync(buffer.AsMemory(0, buffer.Length), ct).ConfigureAwait(false);
                    if (read == 0)
                        break;

                    copied = checked(copied + read);
                    if (copied > weights.Bytes)
                    {
                        throw new InvalidDataException(Loc.T("host.import.tooLarge",
                            ("file", Path.GetFileName(weights.FileName)), ("bytes", weights.Bytes.ToString("N0", Loc.Culture))));
                    }

                    hash.AppendData(buffer, 0, read);
                    await target.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                    progress?.Report(copied);
                }
                await target.FlushAsync(ct).ConfigureAwait(false);
                target.Flush(flushToDisk: true);
            }

            if (copied != weights.Bytes)
            {
                throw new InvalidDataException(Loc.T("host.import.wrongSize",
                    ("size", copied.ToString("N0", Loc.Culture)), ("file", weights.FileName),
                    ("bytes", weights.Bytes.ToString("N0", Loc.Culture))));
            }

            string actualHash = Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
            if (!string.Equals(actualHash, weights.Sha256, StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    Loc.T("host.import.wrongHash", ("actual", actualHash), ("expected", weights.Sha256)));
            }

            File.Move(staging, destination, overwrite: true);
            Notify(destination);
        }
        finally
        {
            if (buffer is not null)
                ArrayPool<byte>.Shared.Return(buffer);
            try { if (staging is not null && File.Exists(staging)) File.Delete(staging); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // An abandoned staging file is never loadable and must not mask the
                // validation/read error that caused this cleanup path.
            }
            _gate.Release();
        }
    }

    /// <summary>
    /// Remove every file of the entry, partial downloads included. Only this entry's names
    /// go: a file it shares with another entry is one set of bytes under two names, and
    /// those bytes stay on disk under the other entry's name, which stays installed.
    /// </summary>
    public void Delete(CatalogModel model)
    {
        string dir = DirectoryFor(model);
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }

    /// <summary>
    /// Delete the model directories of retired catalog entries, and say how much that freed.
    ///
    /// <para>
    /// A directory is named by its entry's id, and an id changes whenever the entry
    /// changes which FILE it points at -- swapping Gemma 4 12B from UD-IQ3_XXS to
    /// UD-IQ2_M turns <c>gemma-4-12b-iq3xxs</c> into <c>gemma-4-12b-iq2m</c>. The old
    /// directory then belongs to no entry, so the Models list cannot show it and the
    /// user cannot delete it: 4.6 GB of a superseded quantization, invisible,
    /// on a device where storage is the scarcest thing there is. This is the only place
    /// that can reclaim it.
    /// </para>
    /// <para>
    /// Only an id the catalog RETIRED is reclaimed (<see cref="ModelCatalog.Retired"/>),
    /// not every id this build does not know. An unknown id may be a NEWER build's entry:
    /// on a Mac the Debug and Release builds share this directory, and a Release build
    /// from the day before, sweeping everything its own catalog did not list, deleted the
    /// installed models of the five entries the Debug build had just added. Such a
    /// directory is kept, and said so; the build that knows it shows it again.
    /// </para>
    /// <para>
    /// Checked against the WHOLE catalog rather than what this device is offered
    /// (<see cref="ModelCatalog.ForDevice"/>), because an entry gated to a larger device
    /// is still a real entry -- deleting weights for a model an iPad can run, because a
    /// phone cannot, would be a data-loss bug wearing a tidy-up's clothes.
    /// </para>
    /// <para>
    /// A folder holds names, not bytes. An orphan that a claimed entry linked a shared file
    /// from, back when the orphan was itself an entry, loses only its own name for that
    /// file, so the sweep can no more take a file a claimed entry lists than
    /// <see cref="Delete"/> can. The bytes it reports freed then overstate: they include
    /// files whose space stays in use under the other name.
    /// </para>
    /// <para>
    /// A folder a claimed entry keeps loses only the earlier releases that a complete current file replaced
    /// (<see cref="CatalogFile.Earlier"/>), for the case that the download could not delete them itself.
    /// </para>
    /// <para>
    /// A retired entry that was re-pointed at another file of the same model has a successor
    /// (<see cref="ModelCatalog.Successors"/>), and the successor first takes over what it can
    /// still use (<see cref="CarryOver"/>): what is reclaimed is the superseded file, not the
    /// companions it shared a folder with.
    /// </para>
    /// </summary>
    /// <param name="catalog">The entries whose folders are kept; the store's catalog when null.</param>
    /// <param name="retired">The ids whose folders are reclaimed; <see cref="ModelCatalog.Retired"/> when null.</param>
    /// <param name="successors">Retired id to the id that replaced it; <see cref="ModelCatalog.Successors"/> when null.</param>
    /// <returns>Bytes freed.</returns>
    public long SweepOrphanedModels(IReadOnlyList<CatalogModel>? catalog = null, IReadOnlyCollection<string>? retired = null,
        IReadOnlyDictionary<string, string>? successors = null)
    {
        string root = Root;
        IReadOnlyList<CatalogModel> entries = catalog ?? _catalog;
        var known = new HashSet<string>(entries.Select(m => m.Id), StringComparer.OrdinalIgnoreCase);
        var reclaimable = new HashSet<string>(retired ?? ModelCatalog.Retired, StringComparer.OrdinalIgnoreCase);
        successors ??= ModelCatalog.Successors;

        long freed = 0;
        IEnumerable<string> directories;
        try { directories = Directory.EnumerateDirectories(root); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return 0; }

        foreach (string directory in directories.ToList())
        {
            string id = Path.GetFileName(directory);
            if (known.Contains(id))
            {
                if (!IsLink(directory))
                {
                    CatalogModel entry = entries.First(m => string.Equals(m.Id, id, StringComparison.OrdinalIgnoreCase));
                    freed += entry.Files.Sum(file => RemoveReplacedReleases(directory, file)) + RemoveReplacedWeights(entry, directory);
                }
                continue;
            }
            if (!reclaimable.Contains(id))
            {
                Console.WriteLine(
                    $"TensorAgent: kept {id}: no entry of this build's catalog claims it and none was "
                    + "retired under that name, so it is most likely a newer build's model");
                continue;
            }
            try
            {
                if (successors.TryGetValue(id, out string? successorId)
                    && entries.FirstOrDefault(m => string.Equals(m.Id, successorId, StringComparison.OrdinalIgnoreCase))
                        is { } successor)
                    CarryOver(directory, id, successor);
                long bytes = Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories)
                    .Sum(f => new FileInfo(f).Length);
                Directory.Delete(directory, recursive: true);
                freed += bytes;
                Console.WriteLine(
                    $"TensorAgent: removed {id}, which no catalog entry "
                    + $"claims any more ({bytes / (1024.0 * 1024.0 * 1024.0):0.0} GB freed)");
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // A sweep that cannot delete is not a reason to fail a launch.
                Console.WriteLine($"TensorAgent: could not remove {directory}: {ex.Message}");
            }
        }

        // And loose FILES, which belong to no entry by construction: this directory
        // holds one sub-folder per catalog id (see DirectoryFor) and nothing else ever
        // writes into it. One can still arrive -- a weights file pushed onto the device
        // by hand, landing beside the per-model folders instead of inside one -- and it
        // is worse off than an orphaned directory: the Models list is built from entries,
        // so a stray file has no row, no size against any model, and no delete button,
        // while being the largest kind of file this app deals in.
        IEnumerable<string> strays;
        try { strays = Directory.EnumerateFiles(root); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return freed; }

        foreach (string file in strays.ToList())
        {
            try
            {
                long bytes = new FileInfo(file).Length;
                File.Delete(file);
                freed += bytes;
                Console.WriteLine(
                    $"TensorAgent: removed the stray file {Path.GetFileName(file)} from the models "
                    + $"directory, which no catalog entry claims ({bytes / (1024.0 * 1024.0 * 1024.0):0.0} GB freed)");
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                Console.WriteLine($"TensorAgent: could not remove {file}: {ex.Message}");
            }
        }
        return freed;
    }

    /// <summary>
    /// Move into <paramref name="successor"/>'s folder what the retired entry's
    /// <paramref name="directory"/> holds that the successor can use, before the sweep deletes it:
    /// <list type="bullet">
    /// <item>a complete copy of a file the successor lists under the same name (a companion both
    /// entries share; "complete" is the exact size, as everywhere in the store), and</item>
    /// <item>whatever sits in a sub-folder. The store itself writes only top-level files, so a
    /// sub-folder is something the user added beside the model for the engine to find, like LTX
    /// 2.5's Ingredients adapter in <c>loras/</c>.</item>
    /// </list>
    /// Nothing the successor already holds is replaced, except a wrong-sized file under a name
    /// it lists, which is a broken download. Every other top-level file -- the superseded
    /// weights, a part file -- stays for the sweep to reclaim.
    /// <para>
    /// A link is never followed. The sweep's delete only unlinks a linked folder, and the
    /// carry-over keeps to that: a retired folder that is itself a link (moved to another disk)
    /// is left alone, and a linked sub-folder (a <c>loras/</c> pointing at a shared library) moves
    /// as the link, not as the files behind it, which belong to the user and other tools. Within
    /// the folder every move is then a rename on the store's volume. A failed move leaves the
    /// retired folder for a later retry, preserving user-added files that cannot be downloaded.
    /// </para>
    /// </summary>
    private void CarryOver(string directory, string retiredId, CatalogModel successor)
    {
        if (IsLink(directory))
            return;
        string target = DirectoryFor(successor);
        if (IsLink(target))
            throw new IOException($"The successor folder {target} is a link; keeping the retired folder for manual migration.");
        long carried = 0;
        int count = 0;
        bool moveFailed = false;

        bool Move(string source, string relative, bool isDirectoryLink)
        {
            string destination = Path.Combine(target, relative);
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
                if (isDirectoryLink)
                    Directory.Move(source, destination);
                else
                {
                    long bytes = new FileInfo(source).Length;
                    File.Move(source, destination);
                    carried += bytes;
                }
                count++;
                return true;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                Console.WriteLine($"TensorAgent: could not move {retiredId}/{relative} to {successor.Id}: {ex.Message}");
                moveFailed = true;
                return false;
            }
        }

        // Top level: the store's own files, of which only a complete companion the successor
        // lists under the same name moves.
        foreach (string file in Directory.EnumerateFiles(directory).ToList())
        {
            string name = Path.GetFileName(file);
            CatalogFile? listed = successor.Files.FirstOrDefault(f => string.Equals(f.FileName, name, StringComparison.Ordinal));
            string destination = Path.Combine(target, name);
            if (listed is null || IsLink(file) || !IsComplete(file, listed) || IsComplete(destination, listed))
                continue;
            try
            {
                if (File.Exists(destination))
                    File.Delete(destination);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                Console.WriteLine($"TensorAgent: could not replace {successor.Id}/{name}: {ex.Message}");
                moveFailed = true;
                continue;
            }
            Move(file, name, isDirectoryLink: false);
        }

        // Sub-folders: what the user added, kept wherever the successor has no entry of that name.
        void Walk(string folder)
        {
            foreach (string sub in Directory.EnumerateDirectories(folder).ToList())
            {
                string relative = Path.GetRelativePath(directory, sub);
                string destination = Path.Combine(target, relative);
                if (IsLink(sub))
                {
                    if (!Directory.Exists(destination) && !File.Exists(destination) && !IsLink(destination))
                        Move(sub, relative, isDirectoryLink: true);
                    continue;
                }
                if (IsLink(destination))
                    throw new IOException($"The successor folder {destination} is a link; keeping the retired folder for manual migration.");
                foreach (string file in Directory.EnumerateFiles(sub).ToList())
                {
                    string fileRelative = Path.GetRelativePath(directory, file);
                    string fileDestination = Path.Combine(target, fileRelative);
                    if (!File.Exists(fileDestination) && !Directory.Exists(fileDestination) && !IsLink(fileDestination))
                        Move(file, fileRelative, isDirectoryLink: false);
                }
                Walk(sub);
            }
        }
        // Enumeration failure or a destination link must leave this folder intact. The sweep
        // catches the exception and retries on a later launch after the user resolves it.
        Walk(directory);
        if (moveFailed)
            throw new IOException($"Some files of {retiredId} could not be moved; keeping its folder for a later migration retry.");

        if (count > 0)
            Console.WriteLine(
                $"TensorAgent: kept {count} item(s) of the retired {retiredId} for {successor.Id}, which replaced it "
                + $"({carried / (1024.0 * 1024.0 * 1024.0):0.0} GB not downloaded again)");
    }

    private static bool IsLink(string path)
    {
        try { return new FileInfo(path).LinkTarget is not null; }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return false; }
    }

    /// <summary>Remove one optional companion (e.g. a projector) to free memory/disk.</summary>
    public void DeleteFile(CatalogModel model, CatalogFile file)
    {
        string path = PathFor(model, file);
        if (File.Exists(path)) File.Delete(path);
        ResumableDownloader.DeletePart(path);
    }

    /// <summary>
    /// Give <paramref name="model"/> the copy of <paramref name="file"/> that another entry
    /// already holds, as a hard link at <paramref name="path"/>. False means download it: no
    /// other entry has a complete copy, or the link could not be made.
    ///
    /// <para>
    /// The copy is not hashed again. It was verified when it was downloaded, and from then
    /// on the store trusts a complete file's size, as every other check here does
    /// (<see cref="IsComplete"/>).
    /// </para>
    /// </summary>
    private bool TryLinkSharedCopy(CatalogModel model, CatalogFile file, string path)
    {
        if (SharedCopy(model, file) is not { } source)
            return false;
        string sourceName = Path.GetRelativePath(Root, source);

        try
        {
            // A wrong-sized file under this name is a broken download, not a copy: the
            // downloader's first act would be to delete it, and left here it would refuse
            // the link.
            if (File.Exists(path))
                File.Delete(path);
            CreateHardLink(source, path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Another volume, a file system without hard links, a sandbox that forbids
            // them: reasons to spend the bandwidth, never reasons to fail the download.
            Console.WriteLine(
                $"TensorAgent: could not link {model.Id}/{file.FileName} to {sourceName} ({ex.Message}); downloading it instead");
            return false;
        }

        // Removed only once the link exists, so a link that fails keeps the part file and
        // the download it falls back to resumes from it instead of starting over.
        try { ResumableDownloader.DeletePart(path); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Console.WriteLine($"TensorAgent: could not remove the stale {ResumableDownloader.PartPath(path)}: {ex.Message}");
        }

        string size = file.Bytes >= 1L << 30
            ? $"{file.Bytes / (1024.0 * 1024.0 * 1024.0):0.0} GB"
            : $"{file.Bytes / (1024.0 * 1024.0):0.##} MB";
        Console.WriteLine(
            $"TensorAgent: linked {model.Id}/{file.FileName} to {sourceName} instead of downloading {size} again");
        return true;
    }

    /// <summary>
    /// A complete copy of <paramref name="file"/> held by another entry of the catalog, or
    /// null. The same artifact is the same SHA-256 and size, whatever either entry names
    /// it, and complete means what it means everywhere here, the exact size -- so a part
    /// file, or a truncated copy left by an interrupted transfer, is never linked.
    /// </summary>
    private string? SharedCopy(CatalogModel model, CatalogFile file) => SharedCopy(model, file, Root);

    private string? SharedCopy(CatalogModel model, CatalogFile file, string root)
    {
        foreach (CatalogModel other in _catalog)
        {
            if (string.Equals(other.Id, model.Id, StringComparison.OrdinalIgnoreCase))
                continue;
            foreach (CatalogFile candidate in other.Files)
            {
                if (candidate.Bytes != file.Bytes
                    || !string.Equals(candidate.Sha256, file.Sha256, StringComparison.OrdinalIgnoreCase))
                    continue;
                string path = Path.Combine(root, other.Id, candidate.FileName);
                if (IsComplete(path, candidate))
                    return path;
            }
        }
        return null;
    }

    private static bool IsComplete(string path, CatalogFile file) => IsComplete(path, file.Bytes);

    private static bool IsComplete(string path, long bytes)
    {
        if (!File.Exists(path)) return false;
        var info = new FileInfo(path);
        // An isolated cache may link an already verified companion. On macOS
        // FileInfo.Length describes the link itself, rather than the model bytes.
        if (info.LinkTarget is not null && info.ResolveLinkTarget(true) is FileInfo target)
            info = target;
        return info.Length == bytes;
    }

    private void Notify(string path)
    {
        try { OnFileCreated?.Invoke(path); }
        catch { /* a backup-exclusion failure must not fail the download */ }
    }
}
