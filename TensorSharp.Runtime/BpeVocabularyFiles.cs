// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace TensorSharp.Runtime
{
    /// <summary>A byte-level BPE tokenizer as Hugging Face checkpoints publish it: <c>vocab.json</c>, <c>merges.txt</c> and, for the control
    /// tokens above the vocabulary, <c>tokenizer_config.json</c>. (A GGUF carries its own.)</summary>
    public static class BpeVocabularyFiles
    {
        /// <summary>The tokenizer of these files. It adds no token before or after a text.</summary>
        /// <param name="configPath">The file with <c>added_tokens_decoder</c>, or null (or a path that is not there): no control tokens.</param>
        /// <param name="endOfText">The control token that ends a text.</param>
        public static BpeTokenizer Read(string vocabPath, string mergesPath, string? configPath = null, string endOfText = "<|endoftext|>")
        {
            var tokens = new Dictionary<int, string>();
            using (JsonDocument vocabulary = JsonDocument.Parse(File.ReadAllBytes(vocabPath)))
                foreach (JsonProperty token in vocabulary.RootElement.EnumerateObject()) tokens[token.Value.GetInt32()] = token.Name;

            var control = new HashSet<int>();
            if (configPath != null && File.Exists(configPath))
            {
                using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(configPath));
                if (config.RootElement.TryGetProperty("added_tokens_decoder", out JsonElement added))
                    foreach (JsonProperty token in added.EnumerateObject())
                        if (int.TryParse(token.Name, out int id) && token.Value.TryGetProperty("content", out JsonElement content))
                        {
                            tokens[id] = content.GetString() ?? "";
                            control.Add(id);
                        }
            }
            if (tokens.Count == 0) throw new InvalidDataException($"'{vocabPath}' has no tokens");

            var vocab = new string[tokens.Keys.Max() + 1];
            var types = new int[vocab.Length];
            Array.Fill(vocab, string.Empty);
            foreach ((int id, string text) in tokens)
            {
                vocab[id] = text;
                types[id] = control.Contains(id) ? 3 : 1;     // 3: a control token
            }
            // The first line names the format's version. Any other one that begins with '#' is a merge of that character.
            string[] merges = File.ReadLines(mergesPath).Where((line, at) => line.Length > 0 && !(at == 0 && line.StartsWith("#version", StringComparison.Ordinal))).ToArray();
            int end = Array.IndexOf(vocab, endOfText);
            return new BpeTokenizer(vocab, types, merges, bosTokenId: end, eosTokenIds: end >= 0 ? new[] { end } : Array.Empty<int>(), addBos: false, addEos: false);
        }
    }
}
