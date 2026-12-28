// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Who starts from what a conversation computed is a setting, one spelling on the server and in a --config file
// (--prefix-cache-isolation lineage|strict|shared) and in the environment (TS_PREFIX_CACHE_ISOLATION). An unknown value is
// refused: it must neither share conversations nor keep them apart in silence. Nothing here sets the process environment.
using System.Text;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

public sealed class PrefixCacheIsolationSettingTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-prefix-cache-isolation-" + Guid.NewGuid().ToString("N"));

    public PrefixCacheIsolationSettingTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Theory]
    [InlineData("lineage", IsolationMode.Lineage)]
    [InlineData("strict", IsolationMode.Strict)]
    [InlineData("shared", IsolationMode.Shared)]
    [InlineData(" Shared ", IsolationMode.Shared)]
    public void EachModeHasOneSpelling(string value, IsolationMode expected)
    {
        Assert.True(PrefixCacheIsolationOption.TryParse(value, out IsolationMode mode));
        Assert.Equal(expected, mode);
        Assert.Equal(value.Trim().ToLowerInvariant(), PrefixCacheIsolationOption.Name(mode));
        Assert.Equal(expected, PrefixCacheIsolationOption.FromValue(value));
    }

    [Theory]
    [InlineData("on")]
    [InlineData("none")]
    [InlineData("share")]
    [InlineData("255")]
    public void OtherWordsAreRefused(string value)
    {
        Assert.False(PrefixCacheIsolationOption.TryParse(value, out _));
        var refused = Assert.Throws<ArgumentException>(() => PrefixCacheIsolationOption.FromValue(value));
        Assert.Contains(PrefixCacheIsolationOption.EnvironmentVariable, refused.Message);
        Assert.Contains("lineage, strict, shared", refused.Message);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("  ")]
    public void NothingChosen_TheServerSharesAndAnEngineInAnotherProgramKeepsConversationsApart(string? value)
    {
        Assert.Equal(IsolationMode.Shared, ServerOptionsBuilder.ReadPrefixCacheIsolation(new[] { "--port", "5000" }, inherited: value));
        Assert.Equal(IsolationMode.Shared, ServerOptionsBuilder.ReadPrefixCacheIsolation(null, inherited: value));
        // A program that embeds the engine has not said that its users may learn of one another's texts.
        Assert.Equal(IsolationMode.Lineage, PrefixCacheIsolationOption.FromValue(value));
        Assert.Equal(IsolationMode.Lineage, new ExecutionOptions().PrefixCacheIsolation);
    }

    [Fact]
    public void TheServerReadsTheFlagLastOneWinning_AndTheFlagBeatsTheVariable()
    {
        static IsolationMode Read(string? inherited, params string[] args) => ServerOptionsBuilder.ReadPrefixCacheIsolation(args, inherited);
        Assert.Equal(IsolationMode.Lineage, Read("lineage", "--port", "5000"));
        Assert.Equal(IsolationMode.Strict, Read(" Strict "));
        Assert.Equal(IsolationMode.Shared, Read("strict", "--prefix-cache-isolation", "shared"));
        Assert.Equal(IsolationMode.Strict, Read(null, "--prefix-cache-isolation=strict"));
        Assert.Equal(IsolationMode.Lineage, Read("shared", "--prefix-cache-isolation", "shared", "--prefix-cache-isolation", "lineage"));
        // The flag wins over the variable, even one that names no mode.
        Assert.Equal(IsolationMode.Shared, Read("nonsense", "--prefix-cache-isolation", "shared"));
    }

    [Fact]
    public void TheServerRefusesAnUnknownValueOfTheFlagOrOfAnInheritedVariable()
    {
        var flag = Assert.Throws<ArgumentException>(() =>
            ServerOptionsBuilder.ReadPrefixCacheIsolation(new[] { "--prefix-cache-isolation", "yes" }, inherited: null));
        Assert.Contains("--prefix-cache-isolation", flag.Message);
        Assert.Contains("'yes'", flag.Message);
        var inherited = Assert.Throws<ArgumentException>(() =>
            ServerOptionsBuilder.ReadPrefixCacheIsolation(new[] { "--port", "5000" }, inherited: "shraed"));
        Assert.Contains(PrefixCacheIsolationOption.EnvironmentVariable, inherited.Message);
        Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.ReadPrefixCacheIsolation(new[] { "--prefix-cache-isolation" }, inherited: null));
    }

    [Fact]
    public void TheServerOptionsAcceptTheFlag()
    {
        // ParseArgs skips what the earlier pass consumed (no unknown-option refusal), in both spellings of a value.
        foreach (string[] args in new[] { new[] { "--prefix-cache-isolation", "shared" }, new[] { "--prefix-cache-isolation=strict" } })
        {
            Exception? ex = Record.Exception(() => ServerOptionsBuilder.Build(args, _dir));
            Assert.False(ex is ArgumentException { Message: var m } && m.StartsWith("Unknown option", StringComparison.Ordinal),
                $"[{string.Join(' ', args)}]: {ex?.Message}");
        }
    }

    [Fact]
    public void AConfigFileCarriesTheFlag()
    {
        string path = Path.Combine(_dir, "preset.json");
        File.WriteAllText(path, "{ \"prefix-cache-isolation\": \"strict\" }");
        string[] expanded = ConfigFileArgs.Expand(new[] { "--config", path });
        Assert.Equal(IsolationMode.Strict, ServerOptionsBuilder.ReadPrefixCacheIsolation(expanded, inherited: null));
    }

    // ---- where the question begins ----

    private const string Marker = "[End of file]";

    private static (List<ChatMessage> History, List<int> Tokens) Prompt(string lastMessage, string role = "user", bool ids = false)
    {
        var history = new List<ChatMessage> { new() { Role = "user", Content = "hello" }, new() { Role = "assistant", Content = "Hi." }, new() { Role = role, Content = lastMessage } };
        string text = string.Concat(history.Select(m => $"<{m.Role}>{m.Content}</{m.Role}>")) + "<assistant>";
        return (history, text.Select(c => (int)c).ToList());
    }

    /// <summary>The words after the last attached file, to the prompt's end: nothing of the file is among them. (The marker itself counts, a
    /// few tokens that every question has.)</summary>
    [Theory]
    [InlineData("What is it about?")]
    [InlineData("")]
    public void TheQuestionBeginsAfterTheLastAttachedFile(string question)
    {
        string file = "[File: a.txt]\n" + new string('x', 5000) + "\n" + Marker;
        foreach (string message in new[] { file + "\n\n" + question, "Compare: " + file + "\n" + file + "\n\n" + question })
        {
            (List<ChatMessage> history, List<int> tokens) = Prompt(message);
            int tail = $"{Marker}\n\n{question}</user><assistant>".Length;
            Assert.Equal(tail, ChatGenerationPipeline.QuestionTokensOf(new Characters(), history, tokens));
        }
    }

    [Fact]
    public void AQuestionOfAnyLength_IsFound()
    {
        for (int length = 0; length < 700; length += 13)
        {
            (List<ChatMessage> history, List<int> tokens) = Prompt("[File: a.txt]\nabc\n" + Marker + new string('q', length));
            Assert.Equal(Marker.Length + length + "</user><assistant>".Length, ChatGenerationPipeline.QuestionTokensOf(new Characters(), history, tokens));
        }
    }

    /// <summary>A pasted text has no end that could be told from the question's beginning; a tool's result is no question; and a stand-in
    /// that the tokenizer cannot write is no error.</summary>
    [Fact]
    public void WhereNoFileEnds_TheCallerDoesNotKnow()
    {
        (List<ChatMessage> history, List<int> tokens) = Prompt("A long text. What is it about?");
        Assert.Null(ChatGenerationPipeline.QuestionTokensOf(new Characters(), history, tokens));
        (history, tokens) = Prompt("[File: a.txt]\nabc\n" + Marker, role: "tool");
        Assert.Equal(0, ChatGenerationPipeline.QuestionTokensOf(new Characters(), history, tokens));
        (history, tokens) = Prompt("[File: a.txt]\nabc\n" + Marker + "\nWhy?");
        tokens.Insert(tokens.Count - 20, -1);
        Assert.Null(ChatGenerationPipeline.QuestionTokensOf(new Characters(), history, tokens));
        // (A template that leaves the file out: the prompt has no marker.)
        Assert.Null(ChatGenerationPipeline.QuestionTokensOf(new Characters(), history, "nothing of it".Select(c => (int)c).ToList()));
        Assert.Equal(0, ChatGenerationPipeline.QuestionTokensOf(new Characters(), new List<ChatMessage>(), tokens));
    }

    private sealed class Characters : ITokenizer
    {
        public string[] Vocab => Array.Empty<string>();
        public int BosTokenId => -1;
        public int[] EosTokenIds => Array.Empty<int>();
        public int VocabSize => char.MaxValue;
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => (int)c).ToList();
        public string Decode(List<int> ids)
        {
            var text = new StringBuilder();
            foreach (int id in ids) text.Append(id < 0 ? throw new ArgumentOutOfRangeException(nameof(ids)) : (char)id);
            return text.ToString();
        }
        public bool IsEos(int tokenId) => false;
        public int LookupToken(string tokenStr) => -1;
        public void AppendTokenBytes(int tokenId, List<byte> buffer) => buffer.AddRange(Encoding.UTF8.GetBytes(((char)tokenId).ToString()));
    }
}
