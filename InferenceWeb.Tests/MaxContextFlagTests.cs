// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.Cli;
using TensorSharp.Models;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Host.Hosting;

namespace InferenceWeb.Tests;

/// <summary>
/// <c>--max-context &lt;N&gt;</c>: the command-line spelling of <c>MAX_CONTEXT</c> on both hosts. Before it the context window
/// could be set only through the environment, which a PC Watch comparison of five engines (2026-12-14) singled out: the
/// others take <c>--ctx-size</c> / <c>--context</c>. One spelling, documented on both --help pages and both usage pages, and
/// a value that is not a positive number of tokens is a configuration error. The process-level checks (the flag wins over
/// an inherited MAX_CONTEXT, a bad value exits 1 on both hosts) are in <see cref="HostLoadRefusalProcessTests"/>; nothing
/// here touches the process environment.
/// </summary>
public sealed class MaxContextFlagTests : IDisposable
{
    private readonly string _baseDir = Path.Combine(Path.GetTempPath(), "ts-max-context-" + Guid.NewGuid().ToString("N"));

    public MaxContextFlagTests() => Directory.CreateDirectory(_baseDir);

    public void Dispose()
    {
        try { Directory.Delete(_baseDir, recursive: true); } catch (IOException) { }
    }

    [Theory]
    [InlineData("262144", 262144)]
    [InlineData(" 4096 ", 4096)]
    [InlineData("1", 1)]
    public void APositiveNumberOfTokensIsAWindow(string value, int expected)
    {
        Assert.True(ContextWindowOption.TryParse(value, out int tokens));
        Assert.Equal(expected, tokens);
    }

    [Theory]
    [InlineData("0")]
    [InlineData("-1")]
    [InlineData("many")]
    [InlineData("1.5")]
    [InlineData("")]
    [InlineData(null)]
    [InlineData("99999999999")]
    public void AnythingElseIsNot(string? value)
    {
        Assert.False(ContextWindowOption.TryParse(value, out int tokens));
        Assert.Equal(0, tokens);
    }

    [Fact]
    public void TheFlagPublishesTheVariableTheLoadersRead()
    {
        // The hosts publish the flag as the one variable every loader reads (ModelBase.ReadConfiguredContextOverride).
        Assert.Equal("--max-context", ContextWindowOption.Flag);
        Assert.Equal("MAX_CONTEXT", ContextWindowOption.EnvironmentVariable);
        Assert.Equal("262144", ContextWindowOption.Format(262144));
    }

    // ---- the server ----------------------------------------------------------------------

    [Fact]
    public void Server_ReadsTheLastMaxContext_InEitherSpelling()
    {
        Assert.Null(ServerOptionsBuilder.ReadMaxContextCliFlag(new[] { "--port", "5000" }));
        Assert.Null(ServerOptionsBuilder.ReadMaxContextCliFlag(null));
        Assert.Equal(8192, ServerOptionsBuilder.ReadMaxContextCliFlag(new[] { "--max-context", "8192" }));
        Assert.Equal(16384, ServerOptionsBuilder.ReadMaxContextCliFlag(new[] { "--max-context=16384" }));
        // A --config file's tokens come first and the command line's after them: the last one wins.
        Assert.Equal(262144, ServerOptionsBuilder.ReadMaxContextCliFlag(
            new[] { "--max-context", "8192", "--port", "5000", "--max-context", "262144" }));
    }

    [Theory]
    [InlineData("0")]
    [InlineData("-4096")]
    [InlineData("lots")]
    public void Server_RefusesAWindowThatIsNotAPositiveNumberOfTokens(string value)
    {
        var ex = Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.ReadMaxContextCliFlag(new[] { "--max-context", value }));
        Assert.Contains("--max-context", ex.Message, StringComparison.Ordinal);
        Assert.Contains("'" + value + "'", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Server_RefusesTheFlagWithoutAValue()
    {
        var ex = Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.ReadMaxContextCliFlag(new[] { "--max-context" }));
        Assert.Contains("--max-context", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Server_BuildAcceptsTheFlag()
    {
        // Consumed by ApplyMaxContextCliFlag in the early pass; Build must step over it and its value, not call it unknown.
        var options = ServerOptionsBuilder.Build(
            new[] { "--model", Path.Combine(_baseDir, "model.gguf"), "--max-context", "65536" }, _baseDir);
        Assert.NotNull(options);
    }

    [Fact]
    public void Server_ATypoSuggestsTheFlag()
    {
        var ex = Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.Build(new[] { "--max-contxt", "8192" }, _baseDir));
        Assert.Contains("Did you mean '--max-context'", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Server_HelpPageDocumentsTheFlagOnce()
    {
        Assert.Single(ServerUsage.DocumentedFlags(), flag => flag == "--max-context");
        var sw = new StringWriter();
        ServerUsage.PrintUsage(sw);
        Assert.Contains("--max-context 262144", sw.ToString(), StringComparison.Ordinal);
    }

    // ---- the CLI ---------------------------------------------------------------------------

    [Fact]
    public void Cli_HelpPageDocumentsTheFlagOnce()
    {
        Assert.Single(CliUsage.DocumentedFlags(), flag => flag == "--max-context");
        var sw = new StringWriter();
        CliUsage.PrintUsage(sw);
        Assert.Contains("--max-context 32768", sw.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void Cli_TakesTheFlagInEitherSpelling()
    {
        // The switch reads a flag in the one spelling NormalizeOptionSpellings writes, which follows the help page's shape:
        // a value placeholder makes --max-context=N two tokens.
        Assert.Equal(new[] { "--max-context", "8192" }, CliUsage.NormalizeOptionSpellings(new[] { "--max-context=8192" }));
        Assert.Equal(new[] { "--max-context", "8192" }, CliUsage.NormalizeOptionSpellings(new[] { "--max-context", "8192" }));
    }

    // ---- the usage pages ------------------------------------------------------------------

    [Theory]
    [InlineData("USAGE.md")]
    [InlineData("USAGE_zh-cn.md")]
    public void BothUsagePagesNameTheFlag(string page)
    {
        string text = File.ReadAllText(Path.Combine(Lfm3AudioFrontEndTests.RepoRoot(), page));
        Assert.Contains("--max-context <N>", text, StringComparison.Ordinal);
    }
}
