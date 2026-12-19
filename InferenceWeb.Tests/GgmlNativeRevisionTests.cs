// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Globalization;
using System.Text.RegularExpressions;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Builds take ggml's newest release unless TENSORSHARP_GGML_GIT_REF pins one (eng/fetch-ggml.sh), so the native bridge
/// reports the release and commit it was compiled against, and that release is one TensorSharp's native code is written
/// for (TensorSharp.GGML.Native/CMakeLists.txt refuses an older checkout at configure time).
/// </summary>
public sealed class GgmlNativeRevisionTests
{
    // TSG_GGML_MIN_VERSION in TensorSharp.GGML.Native/CMakeLists.txt.
    private static readonly Version MinimumGgml = new(1, 3, 0);

    private readonly ITestOutputHelper _output;

    public GgmlNativeRevisionTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void NativeBridgeReportsTheGgmlReleaseItWasBuiltFrom()
    {
        string revision = GgmlBasicOps.GgmlRevision();
        _output.WriteLine(revision);
        // "ggml 1.3.0 (v1.3.0, <40-hex commit>)"; the tag is absent when the checkout does not sit on a fetched tag, and the
        // commit reads "unknown" for a source copy without Git metadata.
        Match m = Regex.Match(revision,
            @"^ggml (?<major>\d+)\.(?<minor>\d+)\.(?<patch>\d+) \((?:(?<tag>[^,()]+), )?(?<commit>[0-9a-f]{40}(?:-modified)?|unknown)\)$");
        Assert.True(m.Success, $"unexpected revision text: {revision}");
        var version = new Version(int.Parse(m.Groups["major"].Value, CultureInfo.InvariantCulture),
            int.Parse(m.Groups["minor"].Value, CultureInfo.InvariantCulture), int.Parse(m.Groups["patch"].Value, CultureInfo.InvariantCulture));
        Assert.True(version >= MinimumGgml, $"{revision} is older than ggml {MinimumGgml}");
    }
}
