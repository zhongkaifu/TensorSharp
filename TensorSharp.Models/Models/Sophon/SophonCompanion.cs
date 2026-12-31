// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.RegularExpressions;

using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// The files Sophon-Realtime publishes beside its thinker: the ear (the audio encoder and its projector), the talker (a
    /// Qwen3-TTS decoder with its code predictor), the talker's codec, and, by release (<see cref="SophonRelease"/>), the voices or
    /// the talker's vocabulary. They are read where they are, as the project ships them (safetensors); a talker or codec tensor is
    /// mapped onto the names the decoder runtime and the networks load, never copied or converted on disk.
    /// <para>
    /// <c>--mmproj</c> names the ear. The rest is found from it, in the published tree or flat in one folder:
    /// </para>
    /// <code>
    /// ear/ear.safetensors                              ear.safetensors
    /// talker/model.safetensors                         talker.safetensors
    /// talker/speech_tokenizer/model.safetensors        speech_tokenizer.safetensors
    /// voices/chelsie_zh.pt (or .npy), ...              chelsie_zh.pt (or .npy), ...
    /// talker/vocab.json, talker/merges.txt             talker_vocab.json, talker_merges.txt
    /// vision/visual.safetensors                        visual.safetensors
    /// </code>
    /// <para>The ear alone is enough to listen; speaking needs the others (<see cref="MissingForSpeech"/> says what is missing), seeing the
    /// last one (v2's).</para>
    /// </summary>
    public sealed partial class SophonCompanion
    {
        /// <summary>What the family looks for beside its model when no <c>--mmproj</c> is given.</summary>
        internal static IReadOnlyList<string> ProjectorFileHints { get; } = new[] { "ear/ear.safetensors", "ear.safetensors" };

        private const string TalkerArchitecture = SophonTalkerModel.ArchitectureId;

        private readonly Dictionary<string, string> _voices = new(StringComparer.OrdinalIgnoreCase);

        private SophonCompanion(string earPath, string root)
        {
            EarPath = earPath;
            Root = root;
        }

        /// <summary>The ear's file (or the thinker's safetensors index, whose shards hold it).</summary>
        public string EarPath { get; }

        /// <summary>The folder the other parts were looked for in.</summary>
        public string Root { get; }

        /// <summary>The talker's safetensors, or null.</summary>
        public string TalkerPath { get; private set; }

        /// <summary>The codec's safetensors, or null.</summary>
        public string CodecPath { get; private set; }

        /// <summary>The voices found, as <c>name_language</c> (<c>chelsie_zh</c>), to their files.</summary>
        public IReadOnlyDictionary<string, string> Voices => _voices;

        /// <summary>The talker's vocabulary (<c>vocab.json</c>) and its merges (<c>merges.txt</c>), or null.</summary>
        public string VocabularyPath { get; private set; }

        public string MergesPath { get; private set; }

        /// <summary>The encoder of the thinker's pictures, or null.</summary>
        public string PicturesPath { get; private set; }

        /// <summary>What speech output lacks of the parts <paramref name="release"/> has, or null when every one is here.</summary>
        public string MissingForSpeech(SophonRelease release)
        {
            var missing = new List<string>();
            if (TalkerPath == null) missing.Add("talker/model.safetensors");
            if (CodecPath == null) missing.Add("talker/speech_tokenizer/model.safetensors");
            if (release.Voices.Count == 0 && _voices.Count == 0) missing.Add("voices/chelsie_zh.pt");
            if (release.TalkerHasItsOwnVocabulary)
            {
                if (VocabularyPath == null) missing.Add("talker/vocab.json");
                if (MergesPath == null) missing.Add("talker/merges.txt");
            }
            return missing.Count == 0 ? null : string.Join(", ", missing);
        }

        // ================================================================ finding the parts

        /// <summary>Whether <paramref name="path"/> is a Sophon-Realtime ear: a safetensors file (or index) with the audio tower
        /// and its projector.</summary>
        public static bool IsCompanion(string path)
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return false;
            try
            {
                if (path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase))
                    return File.ReadAllText(path).Contains("\"audio_tower.conv2d1.weight\"", StringComparison.Ordinal);
                if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)) return false;
                using var file = new SafetensorsFile(path);
                return file.HasTensor("audio_tower.conv2d1.weight") && file.HasTensor("multi_modal_projector.linear_2.weight");
            }
            catch (Exception e) when (e is InvalidDataException or JsonException or IOException)
            {
                return false;
            }
        }

        /// <summary>The companion whose ear is <paramref name="earPath"/>.</summary>
        public static SophonCompanion Locate(string earPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(earPath);
            string full = Path.GetFullPath(earPath), directory = Path.GetDirectoryName(full);
            string root = Path.GetFileName(directory) is "ear" or "thinker" ? Path.GetDirectoryName(directory) : directory;
            var found = new SophonCompanion(full, root)
            {
                TalkerPath = First(root, "talker/model.safetensors", "talker.safetensors"),
                CodecPath = First(root, "talker/speech_tokenizer/model.safetensors", "speech_tokenizer/model.safetensors", "speech_tokenizer.safetensors"),
                VocabularyPath = First(root, "talker/vocab.json", "talker_vocab.json"),
                MergesPath = First(root, "talker/merges.txt", "talker_merges.txt"),
                PicturesPath = First(root, "vision/visual.safetensors", "visual.safetensors"),
            };
            foreach (string folder in new[] { Path.Combine(root, "voices"), root })
            {
                if (!Directory.Exists(folder)) continue;
                foreach (string file in Directory.EnumerateFiles(folder).OrderBy(f => f, StringComparer.Ordinal))
                    if (VoiceFile().IsMatch(Path.GetFileName(file)))
                        found._voices.TryAdd(Path.GetFileNameWithoutExtension(file), file);
            }
            return found;
        }

        [GeneratedRegex(@"^[\w-]+_[a-z]{2}\.(npy|pt)$", RegexOptions.CultureInvariant)]
        private static partial Regex VoiceFile();

        private static string First(string root, params string[] candidates)
            => candidates.Select(c => Path.Combine(root, c)).FirstOrDefault(File.Exists);

        // ================================================================ opening them

        /// <summary>The ear's tensors under their own names.</summary>
        internal GgufFile OpenEar() => Map(EarPath, name =>
            name.StartsWith("audio_tower.", StringComparison.Ordinal) || name.StartsWith("multi_modal_projector.", StringComparison.Ordinal) ? name : null,
            new Dictionary<string, object> { ["general.architecture"] = "sophon-ear" });

        /// <summary>The talker: its decoder under the shared runtime's names (<c>blk.N.*</c>), the rest under its own.</summary>
        internal GgufFile OpenTalker()
        {
            string config = Path.Combine(Path.GetDirectoryName(TalkerPath), "config.json");
            return Map(TalkerPath, TalkerName, TalkerMetadata(File.Exists(config) ? config : null));
        }

        /// <summary>The codec's tensors under their own names.</summary>
        internal GgufFile OpenCodec() => Map(CodecPath, name => name, new Dictionary<string, object> { ["general.architecture"] = "sophon-codec" });

        /// <summary>The picture encoder: a Qwen-VL tower (<see cref="QwenVLVisionTower"/>) under the names of its projector files, its sizes read off
        /// its tensors. What those do not tell is the tower's own default.</summary>
        internal GgufFile OpenPictures()
        {
            GgufFile file = Map(PicturesPath, PictureName, new Dictionary<string, object> { ["general.architecture"] = "clip" });
            try
            {
                uint Extent(string tensor, int at) => file.Tensors.TryGetValue(tensor, out GgufTensorInfo info) && info.Shape.Length > at ? checked((uint)info.Shape[at])
                    : throw new InvalidDataException($"'{PicturesPath}' is not Sophon-Realtime's picture encoder: it has no '{tensor}'");
                uint blocks = 0, patch = Extent("v.patch_embd.weight", 0);
                while (file.Tensors.ContainsKey($"v.blk.{blocks}.ln1.weight")) blocks++;
                file.Metadata["clip.vision.patch_size"] = patch;
                file.Metadata["clip.vision.image_size"] = patch * (uint)Math.Round(Math.Sqrt(Extent("v.position_embd.weight", 1)));
                file.Metadata["clip.vision.embedding_length"] = Extent("v.position_embd.weight", 0);
                file.Metadata["clip.vision.feed_forward_length"] = Extent("v.blk.0.ffn_up.weight", 1);
                file.Metadata["clip.vision.block_count"] = blocks;
                file.Metadata["clip.vision.projection_dim"] = Extent("mm.2.weight", 1);
                return file;
            }
            catch
            {
                file.Dispose();
                throw;
            }
        }

        /// <summary>Tensor <paramref name="name"/> of a mapped part as F32 values, whatever float format it is stored in.</summary>
        internal static float[] ReadValues(GgufFile file, string name, out long[] ne)
        {
            if (!file.Tensors.TryGetValue(name, out GgufTensorInfo info))
                throw new InvalidDataException($"Sophon-Realtime's files have no tensor '{name}'");
            ne = Array.ConvertAll(info.Shape, d => checked((long)d));
            var values = new float[info.NumElements];
            if (info.Type == GgmlTensorType.F32) file.ReadTensorDataToFloat32(info, values, values.LongLength);
            else NativeDequant.DequantizeToFloat32((int)info.Type, file.ReadTensorData(info), 0, values, 0, values.LongLength);
            return values;
        }

        /// <summary>The bytes a voice's file, and what is packed in it, may have at most. (The published ones have 8 KB.)</summary>
        private const int LargestVoice = 1 << 20;

        /// <summary>Voice <paramref name="key"/>'s speaker vector of <paramref name="width"/> values. Null for a file beside the ear
        /// that is named like a voice and is none: another program's may lie there. One in <c>voices/</c> must be a voice.</summary>
        internal float[] ReadVoice(string key, int width)
        {
            string path = _voices[key];
            try
            {
                if (new FileInfo(path).Length > LargestVoice) throw TooLarge();
                byte[] bytes = path.EndsWith(".npy", StringComparison.OrdinalIgnoreCase) ? ReadNpy(path) : ReadTorch(path);
                float[] vector = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
                return vector.Length == width ? vector
                    : throw new InvalidDataException($"it has {vector.Length} values where the talker is {width} wide");
            }
            catch (InvalidDataException e)
            {
                string told = $"'{path}' is not a voice of this talker: {e.Message}";
                if (Path.GetFileName(Path.GetDirectoryName(path)) == "voices") throw new InvalidDataException(told, e);
                Console.WriteLine($"Sophon-Realtime: {told}; it is left out");
                return null;
            }
        }

        private static InvalidDataException TooLarge() => new("it is larger than a voice can be");

        /// <summary>The values of a one-dimensional little-endian F32 .npy.</summary>
        private static byte[] ReadNpy(string path)
        {
            byte[] file = File.ReadAllBytes(path);
            if (file.Length < 12 || file[0] != 0x93 || !file.AsSpan(1, 5).SequenceEqual("NUMPY"u8))
                throw new InvalidDataException("it is not a .npy file");
            bool wide = file[6] >= 2;
            int length = wide ? checked((int)BitConverter.ToUInt32(file, 8)) : BitConverter.ToUInt16(file, 8);
            int data = (wide ? 12 : 10) + length;
            string header = data <= file.Length ? System.Text.Encoding.ASCII.GetString(file, wide ? 12 : 10, length) : "";
            if (!header.Contains("'<f4'", StringComparison.Ordinal) || (file.Length - data) % 4 != 0)
                throw new InvalidDataException("it is not a vector of F32 values");
            return file[data..];
        }

        /// <summary>The one F32 storage of a torch.save'd vector: the archive's <c>data/0</c>. Nothing is unpickled.</summary>
        private static byte[] ReadTorch(string path)
        {
            using ZipArchive archive = ZipFile.OpenRead(path);
            ZipArchiveEntry pickle = archive.Entries.FirstOrDefault(e => e.FullName.EndsWith("/data.pkl", StringComparison.Ordinal));
            ZipArchiveEntry[] storages = archive.Entries.Where(e => e.FullName.Contains("/data/", StringComparison.Ordinal)
                && !e.FullName.Contains("/.data/", StringComparison.Ordinal)).ToArray();
            if (pickle == null || storages.Length != 1 || ReadAll(pickle).AsSpan().IndexOf("FloatStorage"u8) < 0)
                throw new InvalidDataException("it is not a single F32 tensor");
            return ReadAll(storages[0]);

            static byte[] ReadAll(ZipArchiveEntry e)
            {
                // (The size the archive names is not to be relied on.)
                var bytes = new byte[LargestVoice + 1];
                using Stream s = e.Open();
                int length = s.ReadAtLeast(bytes, bytes.Length, throwOnEndOfStream: false);
                return length <= LargestVoice ? bytes[..length] : throw TooLarge();
            }
        }

        // ================================================================ mapping

        /// <summary>The tensors of the safetensors at <paramref name="path"/> (a file, or an index with its shards) that
        /// <paramref name="rename"/> names, as a GGUF view over the files' own bytes.</summary>
        private static GgufFile Map(string path, Func<string, string> rename, IReadOnlyDictionary<string, object> metadata)
        {
            using SafetensorsModel model = SafetensorsModel.Open(path);
            var views = new List<(string Path, GgufTensorInfo Tensor)>();
            foreach (SafetensorsFile file in model.Files)
            {
                foreach (SafetensorTensorInfo tensor in file.Tensors.Values.OrderBy(t => t.Begin))
                {
                    if (rename(tensor.Name) is not { } name) continue;
                    ulong[] shape = tensor.Shape.Reverse().Select(d => (ulong)d).ToArray();
                    views.Add((file.Path, new GgufTensorInfo
                    {
                        Name = name,
                        Shape = shape.Length == 0 ? new ulong[] { 1 } : shape,
                        Type = tensor.Dtype switch
                        {
                            SafetensorDtype.F32 => GgmlTensorType.F32,
                            SafetensorDtype.F16 => GgmlTensorType.F16,
                            SafetensorDtype.BF16 => GgmlTensorType.BF16,
                            _ => throw new NotSupportedException($"'{Path.GetFileName(path)}': tensor '{tensor.Name}' holds {tensor.Dtype} values"),
                        },
                        Offset = checked((ulong)(file.DataOffset + tensor.Begin)),
                    }));
                }
            }
            return GgufFile.OpenMappedView(metadata, views);
        }

        [GeneratedRegex(@"^(?:model\.)?visual\.(?:blocks\.(\d+)\.)?(.+)\.(weight|bias)$", RegexOptions.CultureInvariant)]
        private static partial Regex PictureTensor();

        /// <summary>The name a tensor of the picture encoder has in a Qwen-VL projector file, or null: it is none of its.</summary>
        private static string PictureName(string name)
        {
            Match tensor = PictureTensor().Match(name);
            if (!tensor.Success) return null;
            string part = (tensor.Groups[1].Success, tensor.Groups[2].Value) switch
            {
                (true, "norm1") => "ln1",
                (true, "norm2") => "ln2",
                (true, "attn.qkv") => "attn_qkv",
                (true, "attn.proj") => "attn_out",
                (true, "mlp.linear_fc1") => "ffn_up",
                (true, "mlp.linear_fc2") => "ffn_down",
                (false, "patch_embed.proj") => "v.patch_embd",
                (false, "pos_embed") => "v.position_embd",
                (false, "merger.norm") => "v.post_ln",
                (false, "merger.linear_fc1") => "mm.0",
                (false, "merger.linear_fc2") => "mm.2",
                _ => throw new InvalidDataException($"unexpected tensor '{name}' in Sophon-Realtime's picture encoder"),
            };
            return (tensor.Groups[1].Success ? $"v.blk.{tensor.Groups[1].Value}.{part}" : part) + "." + tensor.Groups[3].Value;
        }

        [GeneratedRegex(@"^talker\.model\.layers\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
        private static partial Regex TalkerLayer();

        private static string TalkerName(string name)
        {
            switch (name)
            {
                case "talker.model.codec_embedding.weight": return "token_embd.weight";
                case "talker.model.norm.weight": return "output_norm.weight";
                case "talker.codec_head.weight": return "output.weight";
            }
            Match layer = TalkerLayer().Match(name);
            if (!layer.Success) return name;
            string part = layer.Groups[2].Value switch
            {
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => "ffn_norm.weight",
                "self_attn.q_proj.weight" => "attn_q.weight",
                "self_attn.k_proj.weight" => "attn_k.weight",
                "self_attn.v_proj.weight" => "attn_v.weight",
                "self_attn.o_proj.weight" => "attn_output.weight",
                "self_attn.q_norm.weight" => "attn_q_norm.weight",
                "self_attn.k_norm.weight" => "attn_k_norm.weight",
                "mlp.gate_proj.weight" => "ffn_gate.weight",
                "mlp.up_proj.weight" => "ffn_up.weight",
                "mlp.down_proj.weight" => "ffn_down.weight",
                _ => throw new InvalidDataException($"unexpected talker tensor '{name}'"),
            };
            return $"blk.{layer.Groups[1].Value}.{part}";
        }

        /// <summary>The decoder's hyperparameters, from the talker's config.json where it is beside the weights (else
        /// Qwen3-TTS-1.7B's, which every published Sophon talker has; the loader checks both against the tensors).</summary>
        private static Dictionary<string, object> TalkerMetadata(string configPath)
        {
            JsonElement talker = default;
            if (configPath != null)
            {
                using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(configPath));
                if (config.RootElement.TryGetProperty("talker_config", out JsonElement section)) talker = section.Clone();
            }
            T Read<T>(string key, T standard, Func<JsonElement, T> parse)
                => talker.ValueKind == JsonValueKind.Object && talker.TryGetProperty(key, out JsonElement v) && v.ValueKind == JsonValueKind.Number
                    ? parse(v) : standard;
            uint Count(string key, uint standard) => Read(key, standard, v => v.GetUInt32());
            float Real(string key, float standard) => Read(key, standard, v => v.GetSingle());
            uint head = Count("head_dim", 128);
            const string p = TalkerArchitecture + ".";
            return new Dictionary<string, object>
            {
                ["general.architecture"] = TalkerArchitecture,
                [p + "block_count"] = Count("num_hidden_layers", 28),
                [p + "context_length"] = Math.Min(Count("max_position_embeddings", 32768), SophonTalkerModel.ContextLength),
                [p + "embedding_length"] = Count("hidden_size", 2048),
                [p + "feed_forward_length"] = Count("intermediate_size", 6144),
                [p + "attention.head_count"] = Count("num_attention_heads", 16),
                [p + "attention.head_count_kv"] = Count("num_key_value_heads", 8),
                [p + "attention.key_length"] = head,
                [p + "attention.value_length"] = head,
                [p + "attention.layer_norm_rms_epsilon"] = Real("rms_norm_eps", 1e-6f),
                [p + "rope.freq_base"] = Real("rope_theta", 1e6f),
                [p + "rope.dimension_count"] = head,
                [p + "vocab_size"] = Count("vocab_size", 3072),
            };
        }
    }
}
