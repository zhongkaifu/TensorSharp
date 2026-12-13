// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The operator's speculation reaches the model loader (docs/design/glm53flash-unified.md D25): a family whose checkpoint carries
// its own drafter (GLM-5.3 Flash's NextN block) loads it only when the run drafts with it, so the hosts' --spec / --spec-type /
// --draft-model must arrive in ModelCreateContext.Speculation. Nothing here sets the process environment: the command lines are
// resolved through the flags' pure parse, and the loads are stopped at a probe architecture before any model is built.
using TensorSharp;
using TensorSharp.Cli;
using TensorSharp.Models.Architecture;

namespace InferenceWeb.Tests;

public sealed class SpeculationLoadContextTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-spec-load-context-{Guid.NewGuid():N}");

    public SpeculationLoadContextTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    // ---------------------------------------------------------------- what a speculation drafts with

    /// <summary>A learned drafter of a kind is drafted with only by an enabled speculation whose algorithm runs on it: auto on
    /// whatever the checkpoint carries, draft-head on a per-token head, block on a block drafter; n-gram on none.</summary>
    [Theory]
    [InlineData(false, null, false, false)]
    [InlineData(true, null, true, true)]
    [InlineData(true, SpeculatorRegistry.Auto, true, true)]
    [InlineData(true, " AUTO ", true, true)]
    [InlineData(true, SpeculatorRegistry.DraftHead, true, false)]
    [InlineData(true, SpeculatorRegistry.Block, false, true)]
    [InlineData(true, SpeculatorRegistry.NGram, false, false)]
    [InlineData(true, "no-such-algorithm", false, false)]
    [InlineData(false, SpeculatorRegistry.DraftHead, false, false)]
    public void DraftsWith_FollowsTheAlgorithm(bool enabled, string? name, bool perToken, bool block)
    {
        var options = new SpeculationOptions { Enabled = enabled, SpeculatorName = name };
        Assert.Equal(perToken, options.DraftsWith(DraftHeadKind.PerToken));
        Assert.Equal(block, options.DraftsWith(DraftHeadKind.Block));
        Assert.False(options.DraftsWith(DraftHeadKind.None));
    }

    // ---------------------------------------------------------------- the hosts' command lines

    /// <summary>The hosts' speculative flags (both hosts apply them through <see cref="SpeculativeCliFlags.Apply"/>, which
    /// publishes exactly what <see cref="SpeculativeCliFlags.Parse"/> returns, and then read them back as
    /// <see cref="SpeculationOptions.FromEnvironment"/>, which is <see cref="SpeculationOptions.FromVariables"/> over the
    /// environment): what each line drafts with, from an empty environment. Only a line that drafts with a per-token head would
    /// load GLM-5.3 Flash's NextN block.</summary>
    [Theory]
    [InlineData(new string[0], false, false)]
    [InlineData(new[] { "--spec" }, true, true)]
    [InlineData(new[] { "--spec", "--spec-type", "auto" }, true, true)]
    [InlineData(new[] { "--spec", "--spec-type=draft-head" }, true, true)]
    [InlineData(new[] { "--spec", "--spec-type", "ngram" }, true, false)]
    [InlineData(new[] { "--spec", "--spec-type", "block" }, true, false)]
    [InlineData(new[] { "--spec-type", "draft-head" }, false, false)]
    [InlineData(new[] { "--spec", "--no-spec" }, false, false)]
    [InlineData(new[] { "--spec-draft", "3", "--spec-pmin", "0", "--spec" }, true, true)]
    public void HostFlags_ResolveWhatTheLoadDraftsWith(string[] args, bool enabled, bool perToken)
    {
        SpeculationOptions options = Resolve(args);
        Assert.Equal(enabled, options.Enabled);
        Assert.Equal(perToken, options.DraftsWith(DraftHeadKind.PerToken));
    }

    /// <summary><c>--draft-model</c> is the request by itself (auto: the head drafts), and an explicit <c>--no-spec</c> anywhere
    /// on the line vetoes it.</summary>
    [Fact]
    public void HostFlags_DraftModelIsTheRequestUnlessVetoed()
    {
        string draft = Path.Combine(_dir, "drafter.gguf");
        File.WriteAllText(draft, "stub");
        Assert.True(Resolve(new[] { "--draft-model", draft }).DraftsWith(DraftHeadKind.PerToken));
        Assert.False(Resolve(new[] { "--no-spec", "--draft-model", draft }).DraftsWith(DraftHeadKind.PerToken));
        IReadOnlyList<(string Variable, string Value)> variables = SpeculativeCliFlags.Parse(new[] { "--draft-model", draft });
        Assert.Equal(new[] { (SpeculationEnvVars.DraftModel, draft), (SpeculationEnvVars.Enabled, "1") }, variables);
    }

    /// <summary>The parse validates as <see cref="SpeculativeCliFlags.Apply"/> always has, before anything would be published.</summary>
    [Theory]
    [InlineData("--spec-type", "eagle-nope")]
    [InlineData("--spec-draft", "0")]
    [InlineData("--spec-pmin", "2")]
    [InlineData("--mtp-spec", null)]
    public void HostFlags_RefuseWhatApplyRefuses(string flag, string? value)
    {
        string[] args = value == null ? new[] { "--spec", flag } : new[] { "--spec", flag, value };
        Assert.Throws<ArgumentException>(() => SpeculativeCliFlags.Parse(args));
    }

    private static SpeculationOptions Resolve(string[] args)
    {
        IReadOnlyList<(string Variable, string Value)> variables = SpeculativeCliFlags.Parse(args);
        return SpeculationOptions.FromVariables(name =>
        {
            string value = null;
            foreach ((string variable, string v) in variables) if (variable == name) value = v;
            return value;
        });
    }

    // ---------------------------------------------------------------- the loads hand it to the factory

    /// <summary>The server's model service hands the speculation its host resolved to every load's
    /// <see cref="ModelCreateContext"/>, through <see cref="ModelService.Speculation"/>.</summary>
    [Fact]
    public void ServerLoad_HandsItsSpeculationToTheFactory()
    {
        SpeculationOptions options = Resolve(new[] { "--spec", "--spec-type", "draft-head" });
        var (path, captured, stop) = ProbeArchitecture();
        using var service = new ModelService(null) { Placement = ModelPlacementOptions.Default, Speculation = options };
        Assert.Same(options, service.LifecycleService.Speculation);
        Assert.Same(stop, Assert.Throws<InvalidOperationException>(() => service.LifecycleService.LoadModel(path, null, "cpu")));
        Assert.Same(options, captured.Value.Speculation);
        Assert.True(captured.Value.Speculation.DraftsWith(DraftHeadKind.PerToken));

        SpeculationOptions ngram = Resolve(new[] { "--spec", "--spec-type", "ngram" });
        using var other = new ModelLifecycleService(null) { Placement = ModelPlacementOptions.Default, Speculation = ngram };
        Assert.Same(stop, Assert.Throws<InvalidOperationException>(() => other.LoadModel(path, null, "cpu")));
        Assert.Same(ngram, captured.Value.Speculation);
        Assert.False(captured.Value.Speculation.DraftsWith(DraftHeadKind.PerToken));
    }

    /// <summary>The library API (what the CLI's startup load calls with the speculation its engine runs) and the CLI's
    /// interactive reload hand theirs to the context too.</summary>
    [Fact]
    public void LibraryAndCliLoads_HandTheirSpeculationToTheFactory()
    {
        var (path, captured, stop) = ProbeArchitecture();
        SpeculationOptions spec = Resolve(new[] { "--spec" });
        Assert.Same(stop, Assert.Throws<InvalidOperationException>(
            () => ModelBase.Create(path, BackendType.Cpu, ModelPlacementOptions.Default, speculation: spec)));
        Assert.Same(spec, captured.Value.Speculation);

        SpeculationOptions plain = Resolve(Array.Empty<string>());
        Assert.Same(stop, Assert.Throws<InvalidOperationException>(() => InteractiveSession.CreateModelForReload(path, BackendType.Cpu,
            attachDraftHead: (ModelBase _, out string error) => { error = null; return true; },
            placement: ModelPlacementOptions.Default, speculation: plain)));
        Assert.Same(plain, captured.Value.Speculation);
        Assert.False(captured.Value.Speculation.DraftsWith(DraftHeadKind.PerToken));

        // A context rebuilt for another placement keeps what it was given.
        ModelCreateContext rebuilt = captured.Value.With(1, null, 2);
        Assert.Same(plain, rebuilt.Speculation);
        Assert.Equal(2, rebuilt.LayerSplitDegree);
    }

    private sealed class Box<T>
    {
        public T Value;
    }

    /// <summary>A GGUF of a fresh architecture whose descriptor records the context it is given and stops the load there.</summary>
    private (string Path, Box<ModelCreateContext> Captured, InvalidOperationException Stop) ProbeArchitecture()
    {
        string architecture = "spec-load-context-" + Guid.NewGuid().ToString("N");
        var captured = new Box<ModelCreateContext>();
        var stop = new InvalidOperationException("Captured the create context before any model was built");
        ModelArchitectureRegistry.Register(new ModelArchitectureDescriptor
        {
            Id = architecture,
            Aliases = [architecture],
            ApplyNativeTunables = context => { captured.Value = context; throw stop; },
            Factory = _ => throw new InvalidOperationException("must not construct a model"),
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: false),
        });
        string path = Path.Combine(_dir, architecture + ".gguf");
        SyntheticGguf.Write(path, [new SyntheticGguf.Str { Key = "general.architecture", V = architecture }], []);
        return (path, captured, stop);
    }
}
