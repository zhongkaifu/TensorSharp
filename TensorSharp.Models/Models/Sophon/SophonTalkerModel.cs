// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Globalization;
using System.Linq;

using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// The decoder of Sophon-Realtime's talker (Qwen3-TTS's, fine-tuned) on the shared runtime: Qwen3's dense layer over a
    /// vocabulary of speech codes. A step takes one row the caller builds - the last frame's 16 codes and the next text token,
    /// summed - and returns the logits of the next frame's first code and its hidden row, from which the code predictor takes
    /// the other 15 (<see cref="SophonCodePredictor"/>). Every reply being spoken is a slot of it, so their steps batch.
    /// <para>Its three-axis rotary positions are equal on every axis in speech, which is the plain NeoX rotary.</para>
    /// </summary>
    internal sealed class SophonTalkerModel : Qwen3DecoderModel
    {
        public const string ArchitectureId = "qwen3tts";

        /// <summary>Frames a context can take: the project's cap (160 s). A longer reply is spoken in segments, each a new
        /// context (<see cref="SophonSpeechText"/>).</summary>
        public const int MaxFrames = 2000;

        /// <summary>The window the runtime serves: <see cref="MaxFrames"/> after the prompt, not the 32,768 positions the
        /// decoder declares.</summary>
        internal const int ContextLength = MaxFrames + 48;

        private readonly bool _asQ8;

        /// <param name="file">The talker's mapped view (<see cref="SophonCompanion.OpenTalker"/>); owned by the model.</param>
        /// <param name="asQ8">Hold the BF16 matrices as Q8_0.</param>
        internal SophonTalkerModel(string path, GgufFile file, BackendType backend, bool asQ8)
            : base(path, backend, file)
        {
            _asQ8 = asQ8;
            Config = new ModelConfig { Architecture = ArchitectureId };
            ParseBaseConfig();
            Config.VocabSize = (int)_gguf.GetUint32(ArchitectureId + ".vocab_size");
            InitializeQwen3(ArchitectureId);
        }

        protected override bool TakesConfiguredContext => false;

        /// <summary>The talker's file also holds its code predictor, its text embedding and projection and the voice encoder,
        /// which other parts read (or nothing does): only the decoder is loaded here.</summary>
        protected override bool ShouldLoadWeight(GgufTensorInfo info)
            => (info.Name.StartsWith("blk.", StringComparison.Ordinal) || info.Name is "token_embd.weight" or "output.weight" or "output_norm.weight")
                && base.ShouldLoadWeight(info);

        /// <summary>Over a q4_0 cache it takes three to five times as long to say the same words; over a q8_0 one it speaks as over f16.</summary>
        protected override string BlockQuantizedKvCacheRefusal(KvCacheDtype requested) => requested == KvCacheDtype.Q4_0
            ? "keeps an f16 K/V cache for a q4_0 request: it draws its words out over a q4_0 cache" : base.BlockQuantizedKvCacheRefusal(requested);

        protected override string FingerprintExtras => $"|qwen3tts|{RotaryIdentity}";

        protected override void PrepareStoredWeights()
        {
            if (!_asQ8) return;
            WeightRequant.MatrixLayout[] layouts = _quantWeights.Where(w => w.Value.Ne0 % 32 == 0)
                .Select(w => new WeightRequant.MatrixLayout(w.Key, w.Value.Ne0, w.Value.Ne1)).ToArray();
            (int count, long before, long after) = WeightRequant.ConvertBf16GroupToQ8_0(_quantWeights, layouts);
            if (count > 0)
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  talker: {count} BF16 matrices held as Q8_0 ({before / 1048576.0:F0} -> {after / 1048576.0:F0} MiB)"));
        }

        /// <summary>The prompt's rows as media of its first positions, then their forward: the last row's logits and hidden
        /// row.</summary>
        internal float[] Prefill(string requestId, float[] rows, float[] hidden)
        {
            int count = rows.Length / Config.HiddenSize;
            var t = new Tensor(_allocator, DType.Float32, count, Config.HiddenSize);
            t.SetElementsAsFloat(rows);
            QueueMedia(t, 0);
            return ForwardUnifiedMediaRows(requestId, new int[count], 0, hidden);
        }
    }
}
