using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.RequestParsers;

namespace InferenceWeb.Tests;

/// <summary>
/// The image-edit (<c>imagePath</c>/<c>imagePaths</c>) and Wan video
/// (<c>imagePath</c>) endpoints read client-supplied paths that must resolve
/// inside the upload directory. These check the confinement at both call sites
/// and in the shared <see cref="UploadPathGuard"/>: paths outside the root —
/// including a sibling directory that merely shares the root's name — are
/// rejected.
/// </summary>
public class UploadRootConfinementTests : IDisposable
{
    private readonly string _baseDir;
    private readonly string _uploadRoot;

    public UploadRootConfinementTests()
    {
        _baseDir = Path.Combine(Path.GetTempPath(), "ts-upload-confine-" + Guid.NewGuid().ToString("N"));
        _uploadRoot = Path.Combine(_baseDir, "uploads");
        Directory.CreateDirectory(_uploadRoot);
    }

    public void Dispose()
    {
        try { Directory.Delete(_baseDir, recursive: true); } catch { /* best effort */ }
    }

    // ---- UploadPathGuard ---------------------------------------------------

    [Fact]
    public void Guard_PathInsideRoot_IsAccepted()
    {
        Assert.True(UploadPathGuard.IsInsideDirectory(_uploadRoot, Path.Combine(_uploadRoot, "img.png")));
        Assert.True(UploadPathGuard.IsInsideDirectory(_uploadRoot, Path.Combine(_uploadRoot, "nested", "img.png")));
    }

    [Fact]
    public void Guard_SiblingDirectorySharingPrefix_IsRejected()
    {
        Assert.False(UploadPathGuard.IsInsideDirectory(_uploadRoot, Path.Combine(_baseDir, "uploads-evil", "img.png")));
    }

    [Fact]
    public void Guard_PathOutsideRoot_IsRejected()
    {
        Assert.False(UploadPathGuard.IsInsideDirectory(_uploadRoot, Path.Combine(_baseDir, "secret.png")));
        Assert.False(UploadPathGuard.IsInsideDirectory(_uploadRoot, _baseDir));
    }

    [Fact]
    public void Guard_TraversalOutOfRoot_IsRejected()
    {
        string traversal = Path.GetFullPath(Path.Combine(_uploadRoot, "..", "secret.png"));
        Assert.False(UploadPathGuard.IsInsideDirectory(_uploadRoot, traversal));
    }

    // ---- Wan video imagePath ----------------------------------------------

    [Fact]
    public void WanParser_ImagePathInsideRoot_IsRead()
    {
        string inside = Path.Combine(_uploadRoot, "cond.png");
        File.WriteAllBytes(inside, new byte[] { 1, 2, 3 });

        var p = VideoGenerationParamsParser.Parse(VideoRequest(inside), Options(), out string error);

        Assert.Null(error);
        Assert.Equal(new byte[] { 1, 2, 3 }, p.ImageBytes);
    }

    [Fact]
    public void WanParser_ImagePathInSiblingDirectory_IsRejected()
    {
        string sibling = Path.Combine(_baseDir, "uploads-evil");
        Directory.CreateDirectory(sibling);
        string outside = Path.Combine(sibling, "cond.png");
        File.WriteAllBytes(outside, new byte[] { 1, 2, 3 });

        var p = VideoGenerationParamsParser.Parse(VideoRequest(outside), Options(), out string error);

        Assert.NotNull(error);
        Assert.Null(p.ImageBytes);
    }

    [Fact]
    public void WanParser_ImagePathOutsideRoot_IsRejected()
    {
        string outside = Path.Combine(_baseDir, "secret.png");
        File.WriteAllBytes(outside, new byte[] { 1, 2, 3 });

        VideoGenerationParamsParser.Parse(VideoRequest(outside), Options(), out string error);

        Assert.NotNull(error);
    }

    // ---- Image-edit imagePath(s) -------------------------------------------

    [Fact]
    public async Task ImageEdit_PathInsideRoot_IsRead()
    {
        string inside = Path.Combine(_uploadRoot, "edit.png");
        File.WriteAllBytes(inside, new byte[] { 4, 5, 6 });
        var images = new List<byte[]>();

        string error = await Adapter().ReadUploadedImagesAsync(
            EditRequest(inside), images, CancellationToken.None);

        Assert.Null(error);
        Assert.Single(images);
        Assert.Equal(new byte[] { 4, 5, 6 }, images[0]);
    }

    [Fact]
    public async Task ImageEdit_PathInSiblingDirectory_IsRejected()
    {
        string sibling = Path.Combine(_baseDir, "uploads-evil");
        Directory.CreateDirectory(sibling);
        string outside = Path.Combine(sibling, "edit.png");
        File.WriteAllBytes(outside, new byte[] { 4, 5, 6 });
        var images = new List<byte[]>();

        string error = await Adapter().ReadUploadedImagesAsync(
            EditRequest(outside), images, CancellationToken.None);

        Assert.NotNull(error);
        Assert.Empty(images);
    }

    [Fact]
    public async Task ImageEdit_PathOutsideRootInImagePathsArray_IsRejected()
    {
        string inside = Path.Combine(_uploadRoot, "ok.png");
        File.WriteAllBytes(inside, new byte[] { 7 });
        string outside = Path.Combine(_baseDir, "secret.png");
        File.WriteAllBytes(outside, new byte[] { 8 });
        var images = new List<byte[]>();

        var request = JsonSerializer.Deserialize<JsonElement>(
            JsonSerializer.Serialize(new { imagePaths = new[] { inside, outside } }));
        string error = await Adapter().ReadUploadedImagesAsync(request, images, CancellationToken.None);

        Assert.NotNull(error);
    }

    // ---- helpers -----------------------------------------------------------

    [Fact]
    public async Task ImageEdit_MaskInsideUploadRootIsDecodedWithAlpha()
    {
        var mask = new TensorSharp.Models.QwenImage.RgbImage(2, 1, new float[] { 0, 0, 0, 1, 1, 1 }, new float[] { 0, 1 });
        TensorSharp.Models.QwenImage.ImageIO.SavePng(Path.Combine(_uploadRoot, "mask.png"), mask);
        var p = new TensorSharp.Models.QwenImage.QwenImageParams();
        await Adapter().ReadUploadedMaskAsync(JsonSerializer.SerializeToElement(new { maskPath = "mask.png" }), p, CancellationToken.None);
        Assert.Equal(2, p.Mask.Width);
        Assert.Equal(mask.Pixels, p.Mask.Pixels);
        Assert.Equal(mask.Alpha, p.Mask.Alpha);
    }

    [Fact]
    public async Task ImageEdit_ForegroundMatteUsesIndependentConfinedUpload()
    {
        var gray = new TensorSharp.Models.QwenImage.RgbImage(1, 1, new float[] { .25f, .25f, .25f });
        var mask = new TensorSharp.Models.QwenImage.RgbImage(1, 1, new float[] { 1, 1, 1 });
        TensorSharp.Models.QwenImage.ImageIO.SavePng(Path.Combine(_uploadRoot, "mask.png"), mask);
        TensorSharp.Models.QwenImage.ImageIO.SavePng(Path.Combine(_uploadRoot, "coverage.png"), gray);
        var p = new TensorSharp.Models.QwenImage.QwenImageParams();
        await Adapter().ReadUploadedMaskAsync(JsonSerializer.SerializeToElement(
            new { maskPath = "mask.png", maskForegroundMattePath = "coverage.png" }), p, CancellationToken.None);
        Assert.Equal(1f, p.Mask.Pixels[0]);
        Assert.Equal(64f / 255f, p.ForegroundMatte.Pixels[0]);

        TensorSharp.Models.QwenImage.ImageIO.SavePng(Path.Combine(_baseDir, "private.png"), gray);
        var error = await Assert.ThrowsAsync<TensorSharp.Chat.WebUiRequestRejectedException>(() => Adapter().ReadUploadedMaskAsync(
            JsonSerializer.SerializeToElement(new { maskPath = "mask.png", maskForegroundMattePath = "../private.png" }),
            new(), CancellationToken.None));
        Assert.Equal(400, error.StatusCode);
    }

    [Theory]
    [InlineData("../secret.png")]
    [InlineData("../uploads-evil/mask.png")]
    [InlineData("missing.png")]
    [InlineData("")]
    public async Task ImageEdit_MaskOutsideRootOrMissingIsRejected(string path)
    {
        File.WriteAllBytes(Path.Combine(_baseDir, "secret.png"), new byte[] { 1, 2, 3 });
        Directory.CreateDirectory(Path.Combine(_baseDir, "uploads-evil"));
        File.WriteAllBytes(Path.Combine(_baseDir, "uploads-evil", "mask.png"), new byte[] { 1, 2, 3 });
        var p = new TensorSharp.Models.QwenImage.QwenImageParams();
        var error = await Assert.ThrowsAsync<TensorSharp.Chat.WebUiRequestRejectedException>(() => Adapter().ReadUploadedMaskAsync(
            JsonSerializer.SerializeToElement(new { maskPath = path }), p, CancellationToken.None));
        Assert.Equal(400, error.StatusCode);
        Assert.Null(p.Mask);
    }

    [Fact]
    public async Task ImageEdit_CorruptMaskIsBadRequest()
    {
        File.WriteAllBytes(Path.Combine(_uploadRoot, "corrupt.png"), new byte[] { 1, 2, 3 });
        var error = await Assert.ThrowsAsync<TensorSharp.Chat.WebUiRequestRejectedException>(() => Adapter().ReadUploadedMaskAsync(
            JsonSerializer.SerializeToElement(new { maskPath = "corrupt.png" }), new(), CancellationToken.None));
        Assert.Equal(400, error.StatusCode);
        Assert.Contains("Cannot decode mask", error.Message);
    }

    [Theory]
    [InlineData("{\"maskPath\":null}")]
    [InlineData("{\"maskPath\":123}")]
    [InlineData("{\"maskMode\":\"grayscale\"}")]
    public async Task ImageEdit_InvalidMaskReferenceIsRejected(string json) => Assert.Equal(400,
        (await Assert.ThrowsAsync<TensorSharp.Chat.WebUiRequestRejectedException>(() => Adapter().ReadUploadedMaskAsync(
            JsonSerializer.Deserialize<JsonElement>(json), new(), CancellationToken.None))).StatusCode);

    [Theory]
    [InlineData("{\"imagePaths\":[null]}")]
    [InlineData("{\"imagePaths\":[42]}")]
    [InlineData("{\"imagePaths\":\"image.png\"}")]
    [InlineData("{\"imagePath\":false}")]
    public async Task ImageEdit_InvalidReferenceEntriesAreNotSilentlyDropped(string json)
    {
        var images = new List<byte[]>();
        Assert.NotNull(await Adapter().ReadUploadedImagesAsync(JsonSerializer.Deserialize<JsonElement>(json), images, CancellationToken.None));
        Assert.Empty(images);
    }

    private ServerHostingOptions Options() => new(
        startupModelPath: null,
        startupMmProjPath: null,
        defaultBackend: "ggml_cpu",
        supportedBackends: null,
        defaultMaxTokens: 100,
        maxTokensPinned: false,
        defaultVideoFrames: 0,
        defaultVideoFps: 0,
                defaultVideoWidth: 0,
                defaultVideoHeight: 0,
                defaultVideoSteps: 0,
        defaultVideoMode: null,
        uploadDirectory: _uploadRoot,
        logDirectory: Path.Combine(_baseDir, "logs"),
        fileLoggingEnabled: false,
        samplingDefaults: null);

    private WebUiAdapter Adapter() => new(
        new ModelService(),
        new SessionManager(),
        Options(),
        new UploadStoragePolicy(_uploadRoot),
        new SkillRegistry(new SkillRegistryOptions()),
        codeRunner: null,
        workspaces: null,
        codeArtifacts: null,
        NullLoggerFactory.Instance);

    private static JsonElement VideoRequest(string imagePath) =>
        JsonSerializer.Deserialize<JsonElement>(
            JsonSerializer.Serialize(new { prompt = "a cat", imagePath }));

    private static JsonElement EditRequest(string imagePath) =>
        JsonSerializer.Deserialize<JsonElement>(
            JsonSerializer.Serialize(new { imagePath }));
}
