// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// --prompt-products f16|int8: one spelling on the CLI, the server and in a --config file, no environment variable. An unknown value is refused, never
// run as another one; with nothing chosen a model family runs its own default. Nothing here sets the process-wide choice.
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

public sealed class PromptProductsSettingTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-prompt-products-" + Guid.NewGuid().ToString("N"));

    public PromptProductsSettingTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Theory]
    [InlineData("f16", PromptProducts.F16)]
    [InlineData("int8", PromptProducts.Int8)]
    [InlineData(" INT8 ", PromptProducts.Int8)]
    public void EachValueHasOneSpelling(string value, PromptProducts expected)
    {
        Assert.True(PromptProductsConfig.TryParse(value, out PromptProducts products));
        Assert.Equal(expected, products);
        Assert.Equal(value.Trim().ToLowerInvariant(), PromptProductsConfig.Name(products));
    }

    [Theory]
    [InlineData("half")]
    [InlineData("q8")]
    [InlineData("default")]
    [InlineData("")]
    public void OtherSpellingsAreRefused(string value)
    {
        Assert.False(PromptProductsConfig.TryParse(value, out _));
        var refused = Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.ReadPromptProductsCliFlag(["--prompt-products", value]));
        Assert.Contains("--prompt-products", refused.Message);
        Assert.Contains("f16, int8", refused.Message);
    }

    [Fact]
    public void TheServerReadsTheFlag_TheLastOneWinning()
    {
        Assert.Null(ServerOptionsBuilder.ReadPromptProductsCliFlag(["--port", "5000"]));
        Assert.Equal(PromptProducts.Int8, ServerOptionsBuilder.ReadPromptProductsCliFlag(["--prompt-products", "int8"]));
        Assert.Equal(PromptProducts.F16, ServerOptionsBuilder.ReadPromptProductsCliFlag(["--prompt-products", "int8", "--prompt-products=f16"]));
        Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.ReadPromptProductsCliFlag(["--prompt-products"]));
    }

    [Fact]
    public void TheServerOptionsAcceptTheFlag()
    {
        // ParseArgs skips what the earlier pass consumed, in both spellings of a value.
        foreach (string[] args in new[] { new[] { "--prompt-products", "f16" }, ["--prompt-products=int8"] })
        {
            Exception? ex = Record.Exception(() => ServerOptionsBuilder.Build(args, _dir));
            Assert.False(ex is ArgumentException { Message: var m } && m.StartsWith("Unknown option", StringComparison.Ordinal), $"[{string.Join(' ', args)}]: {ex?.Message}");
        }
    }

    [Fact]
    public void AConfigFileCarriesTheFlag()
    {
        string path = Path.Combine(_dir, "preset.json");
        File.WriteAllText(path, "{ \"prompt-products\": \"f16\" }");
        Assert.Equal(PromptProducts.F16, ServerOptionsBuilder.ReadPromptProductsCliFlag(ConfigFileArgs.Expand(["--config", path])));
    }

    [Fact]
    public void AFlowsChoiceEndsWithIt()
    {
        PromptProducts? before = PromptProductsConfig.Current;
        using (PromptProductsConfig.ForCurrentFlowInTests(PromptProducts.Int8))
        {
            Assert.Equal(PromptProducts.Int8, PromptProductsConfig.Current);
            using (PromptProductsConfig.ForCurrentFlowInTests(PromptProducts.F16)) Assert.Equal(PromptProducts.F16, PromptProductsConfig.Current);
            Assert.Equal(PromptProducts.Int8, PromptProductsConfig.Current);
        }
        Assert.Equal(before, PromptProductsConfig.Current);
    }
}
