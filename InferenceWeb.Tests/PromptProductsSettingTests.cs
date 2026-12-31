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

    /// <summary>The families that round by themselves are those whose prompts were measured; the flag decides for any. (Other backends have no such
    /// arithmetic, and their checkpoints say nothing of it.)</summary>
    [Theory]
    [InlineData("nemochonk", true)]
    [InlineData("qwen4exp", true)]
    [InlineData("duplexjev", true)]   // Sophon-Realtime v2's thinker, a Qwen 3.5
    [InlineData("qwen35", false)]
    [InlineData("gpt-oss", false)]
    public void AFamilyRoundsByItselfWhereItWasMeasured(string family, bool rounds)
    {
        string path = Path.Combine(_dir, family + ".gguf");
        path = family switch
        {
            "nemochonk" => new NemoChonkSyntheticModelBuilder { Vocab = 128 }.Write(path),
            "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(path),
            "duplexjev" => new Qwen35DenseSyntheticModelBuilder { Tags = ["text", "duplexjev"] }.Write(path),
            "qwen35" => new Qwen35DenseSyntheticModelBuilder().Write(path),
            _ => new GptOssSyntheticModelBuilder().Write(path),
        };
        foreach (PromptProducts? chosen in new PromptProducts?[] { null, PromptProducts.Int8, PromptProducts.F16 })
        {
            using IDisposable? flow = chosen is { } products ? PromptProductsConfig.ForCurrentFlowInTests(products) : null;
            using StandardDecoderModel model = family switch
            {
                "nemochonk" => new NemoChonkRuntimeModel(path, BackendType.Cpu),
                "qwen4exp" => new Qwen4ExpRuntimeModel(path, BackendType.Cpu),
                "duplexjev" or "qwen35" => new Qwen35RuntimeModel(path, BackendType.Cpu),
                _ => new GptOssRuntimeModel(path, BackendType.Cpu),
            };
            Assert.Equal(chosen is { } asked ? asked == PromptProducts.Int8 : rounds, model.PromptRowsRound);
            Assert.EndsWith("|cpu", model.CheckpointNamespace);
        }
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
