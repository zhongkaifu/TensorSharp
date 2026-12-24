// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Cli;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>The interactive CLI keeps what each turn's prompt ended with, as the server's transcripts do, so the next prompt
/// begins with exactly the tokens the cache holds.</summary>
public sealed class InteractiveSessionHistoryTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-cli-history-{Guid.NewGuid():N}.gguf");

    public InteractiveSessionHistoryTests() => BackendFailureWarmupTests.WriteProbeGguf(_path);
    public void Dispose() => File.Delete(_path);

    /// <summary>Without the header its prompt opened the answer with, a thinking-off turn of Muse was rendered back as
    /// "&lt;|start|&gt;assistantIt has 7 lines.": no message at all, and no reuse from there on.</summary>
    [Theory]
    [InlineData("muse-glimmer", "chat_template.jinja")]
    [InlineData("muse-glimmer-1.5", "chat_template_1_5.jinja")]
    public void AThinkingOffTurnIsRenderedBackAsItWasCached(string architecture, string template)
    {
        using Stream stream = typeof(InteractiveSessionHistoryTests).Assembly.GetManifestResourceStream("InferenceWeb.Tests.Fixtures.MuseGlimmer." + template);
        using var reader = new StreamReader(stream);
        using var model = new AnsweringModel(_path, architecture, reader.ReadToEnd());
        var session = new InteractiveSession(model, _path, BackendType.Cpu, null, new GgufPromptRenderer(), SamplingConfig.Greedy, null,
            enableThinking: false, maxTokens: 64, NullLogger.Instance) { PrefixCacheEnabled = false };
        TextWriter originalOutput = Console.Out;
        using var output = new StringWriter();
        Console.SetOut(output);
        try { session.RunWithInput(new StringReader("How many lines?\nAre you sure?\n/exit\n"), allowSteering: false); }
        finally { Console.SetOut(originalOutput); }

        Assert.DoesNotContain("[error]", output.ToString());
        Assert.Equal(2, model.Runs.Count);
        Assert.EndsWith(" to=user<|message|>" + AnsweringModel.Reply, model.Runs[0]);
        Assert.StartsWith(model.Runs[0] + "<|eot|><|start|>user<|message|>Are you sure?", model.Runs[1]);
        Assert.Contains("Assistant: " + AnsweringModel.Reply, output.ToString());
    }

    /// <summary>Writes the same reply after every prompt, one character a token.</summary>
    private sealed class AnsweringModel : ModelBase
    {
        public const string Reply = "It has 7 lines.";
        private readonly StringBuilder _seen = new();
        private int _written = -1;
        /// <summary>Each run's tokens as text: the prompt and what was generated after it.</summary>
        public List<string> Runs { get; } = [];

        public AnsweringModel(string path, string architecture, string template) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = architecture, VocabSize = 128, NumLayers = 1, ChatTemplate = template };
            Tokenizer = new CharacterTokenizer();
            _maxContextLength = 32_768;
        }

        protected override float[] ForwardCore(int[] tokens)
        {
            if (_seen.Length == 0) { Runs.Add(""); _written = 0; }
            foreach (int token in tokens) _seen.Append((char)token);
            Runs[^1] = _seen.ToString();
            var logits = new float[128];
            logits[_written < Reply.Length ? Reply[_written++] : 1] = 10;
            return logits;
        }

        protected override void ResetKVCacheCore() => _seen.Clear();
    }

    private sealed class CharacterTokenizer : ITokenizer
    {
        public string[] Vocab => Enumerable.Range(0, 128).Select(i => ((char)i).ToString()).ToArray();
        public int VocabSize => 128;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 1 };
        public bool IsEos(int id) => id == 1;
        public int LookupToken(string token) => token.Length == 1 ? token[0] : -1;
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => c < 128 ? (int)c : '?').ToList();
        public string Decode(List<int> tokens) => new(tokens.Select(id => (char)id).ToArray());
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.Add((byte)token);
    }
}
