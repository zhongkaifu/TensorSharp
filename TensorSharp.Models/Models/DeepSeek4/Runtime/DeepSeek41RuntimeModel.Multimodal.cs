// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;

using TensorSharp.Graph;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4.1's image input on the shared runtime (docs/design/deepseek-unified.md G11, stage S7). The tower is
    /// <see cref="DeepSeek41VisionTower"/> (graph programs on this model's executor), loaded from TensorSharp's companion
    /// (<c>deepseek41.vision.gguf</c>) or llama.cpp's mmproj. Each image placeholder of the prompt becomes the image's span
    /// (<see cref="DeepSeek41MultimodalPrompt"/>: START, each merged row and NEWLINE, END), whose rows enter the forward through
    /// the media queue (<see cref="StandardDecoderModel.QueueMedia"/>) over the image tokens' embeddings. A span's rows, its
    /// delimiters included, differ from text rows in three places, as the checkpoint was trained:
    /// <list type="bullet">
    /// <item>they rank the routed experts with the visual router bias (<c>exp_probs_b_vl</c>: the companion's
    /// <c>layers.N.ffn.gate.bias_vl</c> or a llama.cpp text GGUF's <c>blk.N.exp_probs_b_vl.bias</c>) instead of
    /// <c>exp_probs_b</c>; the weights stay the unbiased scores (<see cref="EmitSelectionBias"/>);</item>
    /// <item>they take no Engram: their gate is zero, and their history entry is -1, which blocks the n-grams of the text rows
    /// after them (DeepSeek41RuntimeModel.Engram.cs);</item>
    /// <item>a forward call that carries them runs every layer over every row (YOCO replays nothing in it:
    /// <see cref="StandardDecoderModel.RowReplay"/>).</item>
    /// </list>
    /// The rows attend causally, as text. Video is frames as timestamped images (chat level); audio is refused
    /// (<see cref="AudioInputSupport.DeepSeek41Message"/>).
    /// </summary>
    internal sealed partial class DeepSeek41RuntimeModel : IVisionCapableModel, IMultimodalPromptExpander, IDeepSeek41Vision
    {
        private DeepSeek41VisionTower _tower;
        private DeepSeek41ImageProcessor _imageProcessor;

        /// <summary>Per layer, the weight [E, 2] holding its text then visual router bias (null: a layer without a selection bias).</summary>
        private string[] _routerBiasPairs;

        /// <summary>The vision tower, or null (no companion loaded).</summary>
        internal DeepSeek41VisionTower VisionTower => _tower;

        public bool IsVisionEncoderLoaded => _tower != null;

        /// <summary>The checkpoint's image token (the tower's; -1 without one).</summary>
        public int ImageTokenId => _tower?.ImageTokenId ?? -1;

        /// <summary>
        /// Load the vision tower of a companion: TensorSharp's <c>deepseek41_vision</c> (its text width, layer count, expert count
        /// and tokenizer fingerprint must be this model's) or llama.cpp's <c>deepseek41v</c> mmproj (its width must be this
        /// model's; it is paired by general.basename / general.version, and the router biases are this GGUF's
        /// <c>blk.N.exp_probs_b_vl.bias</c>). The image token must be the tokenizer's image placeholder.
        /// </summary>
        public void LoadVisionEncoder(string mmProjPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            var tower = new DeepSeek41VisionTower(mmProjPath, _allocator, _backend);
            string[] pairs;
            try
            {
                string file = Path.GetFileName(mmProjPath);
                if (tower.TextDim != Config.HiddenSize)
                    throw new NotSupportedException($"'{file}' projects images to rows of {tower.TextDim}; {Config.Architecture} embeds rows of " +
                        $"{Config.HiddenSize}. Load the companion made for this model.");
                if (tower.ImageTokenId < 0 || tower.ImageTokenId >= Config.VocabSize
                    || Tokenizer.LookupToken(ChatTemplate.DeepSeek41ImagePlaceholder) != tower.ImageTokenId)
                    throw new NotSupportedException($"'{file}' uses image token {tower.ImageTokenId}, which is not this tokenizer's " +
                        $"{ChatTemplate.DeepSeek41ImagePlaceholder}: the companion does not match this text model.");
                if (!tower.IsMmproj && (tower.TextLayers != Config.NumLayers || tower.Experts != ExpertCount || tower.TokenizerHash != _engram.TokenizerHash))
                    throw new NotSupportedException($"'{file}' was prepared for a text model of {tower.TextLayers} layers and {tower.Experts} " +
                        $"experts with another tokenizer; this one has {Config.NumLayers} layers and {ExpertCount} experts.");
                if (tower.IsMmproj) CheckPairing(tower, file);
                pairs = AddRouterBiasPairs(tower);
            }
            catch
            {
                tower.Dispose();
                throw;
            }
            _tower?.Dispose();
            _tower = tower;
            _imageProcessor = tower.CreateImageProcessor();
            _routerBiasPairs = pairs;
            Console.WriteLine($"{Config.Architecture}: vision tower from '{Path.GetFileName(mmProjPath)}' ({(tower.IsMmproj ? "llama.cpp mmproj" : "TensorSharp companion")}): " +
                $"{tower.Layers} layers of {tower.Dim}, {tower.Heads} heads, patch {tower.PatchSize}, merge {tower.DownsampleRatio}, up to " +
                $"{tower.MaxImageTokens} rows an image, {(tower.Bf16Activations ? "BF16" : "F32")} activations, on {tower.Graph.Executor.GetType().Name}");
        }

        /// <summary>An mmproj names its checkpoint by general.basename / general.version: two that differ refuse; a file that
        /// does not say is accepted with a warning (the legacy's rule).</summary>
        private void CheckPairing(DeepSeek41VisionTower tower, string file)
        {
            string basename = _gguf.GetString("general.basename") ?? "", version = _gguf.GetString("general.version") ?? "";
            static bool Differ(string a, string b) => a.Length > 0 && b.Length > 0 && a != b;
            if (Differ(tower.SourceBasename, basename) || Differ(tower.SourceVersion, version))
                throw new NotSupportedException($"'{file}' is the mmproj of {tower.SourceBasename} {tower.SourceVersion}; this text model is " +
                    $"{basename} {version}.");
            if (tower.SourceBasename.Length == 0 || basename.Length == 0 || tower.SourceVersion.Length == 0 || version.Length == 0)
                Console.Error.WriteLine($"[{Config.Architecture}] warning: the mmproj or the text GGUF lacks general.basename/version, so their " +
                    "pairing cannot be checked");
        }

        /// <summary>Each routed layer's text and visual router biases as one weight [E, 2] (row 0 text, row 1 visual: an image
        /// row picks row 1, so neither is blended), named per layer; the visual biases from the companion or this GGUF.</summary>
        private string[] AddRouterBiasPairs(DeepSeek41VisionTower tower)
        {
            int layers = Config.NumLayers, experts = ExpertCount;
            var names = new string[layers];
            var made = new List<(string, Tensor)>();
            try
            {
                for (int l = 0; l < layers; l++)
                {
                    // A layer that ranks by a selection bias (every routed V4.1 layer past the hash-routed ones).
                    if (!OwnsLayer(l) || MoeRouter(l).SelectionBias is not { } textBias || !_weights.TryGetValue(textBias, out Tensor t)) continue;
                    float[] text = t.GetElementsAsFloat(experts);
                    float[] visual = tower.IsMmproj ? TextGgufVisualBias(l) : tower.RouterBias(l);
                    if (visual == null || visual.Length != experts)
                        throw new NotSupportedException($"{Family}: layer {l}'s visual router bias has {visual?.Length ?? 0} values, not {experts}.");
                    foreach (float v in visual)
                        if (!float.IsFinite(v)) throw new NotSupportedException($"{Family}: layer {l}'s visual router bias is not finite.");
                    var pair = new float[2L * experts];
                    text.CopyTo(pair, 0);
                    visual.CopyTo(pair, experts);
                    var tensor = new Tensor(_allocator, DType.Float32, 2, experts);
                    tensor.SetElementsAsFloat(pair);
                    names[l] = LayerName(l, "exp_probs_b_text_vision.bias");
                    made.Add((names[l], tensor));
                }
            }
            catch
            {
                foreach (var (_, tensor) in made) tensor.Dispose();
                throw;
            }
            foreach (var (name, tensor) in made)
            {
                if (_weights.Remove(name, out Tensor old)) old.Dispose();
                _weights[name] = tensor;
            }
            return names;
        }

        /// <summary>Per layer, this GGUF's <c>blk.N.exp_probs_b_vl.bias</c> (llama.cpp's layout; null where absent), read at load.</summary>
        private float[][] _textGgufVisualBias;

        /// <summary>Reads the text GGUF's visual router biases while its file is open (an mmproj takes them from here).</summary>
        private void ReadTextGgufVisualBiases()
        {
            _textGgufVisualBias = new float[Config.NumLayers][];
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!_gguf.Tensors.TryGetValue(LayerName(l, "exp_probs_b_vl.bias"), out GgufTensorInfo info)) continue;
                var values = new float[info.NumElements];
                if (info.Type == GgmlTensorType.F32) _gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
                else NativeDequant.DequantizeToFloat32((int)info.Type, _gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
                _textGgufVisualBias[l] = values;
            }
        }

        /// <summary>Layer <paramref name="layer"/>'s <c>blk.N.exp_probs_b_vl.bias</c> from this (llama.cpp) GGUF.</summary>
        private float[] TextGgufVisualBias(int layer)
            => _textGgufVisualBias?[layer] ?? throw new NotSupportedException(
                "this mmproj needs the text GGUF's image routing biases (blk.N.exp_probs_b_vl.bias), which this model lacks; prepare " +
                "deepseek41.vision.gguf with eng/dsv41-prepare-vision.py instead");

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition)
        {
            ArgumentNullException.ThrowIfNull(embeddings);
            if (_tower == null)
            {
                embeddings.Dispose();
                throw new InvalidOperationException(NoCompanion);
            }
            QueueMedia(embeddings, insertPosition);
        }

        private const string NoCompanion =
            "Image input requires a V4.1 vision companion: --mmproj with the prepared deepseek41.vision.gguf or llama.cpp's deepseek41v mmproj.";

        /// <summary>The image at <paramref name="path"/> as its span rows [span, hidden] on this model's allocator (the caller
        /// owns them): the official preprocessing (outside the GPU lock), then the tower.</summary>
        public Tensor EncodeImage(string path)
        {
            DeepSeek41VisionTower tower = _tower ?? throw new InvalidOperationException(NoCompanion);
            var (patches, grid) = RunOutsideGpuComputeLock(() => _imageProcessor.ProcessImage(path));
            float[] span = tower.EncodeSpan(patches, grid.PatchRows, grid.PatchColumns);
            int rows = span.Length / Config.HiddenSize;
            if (rows != grid.TokenCount)
                throw new InvalidOperationException($"DeepSeek V4.1 vision returned {rows} rows for an image of {grid.TokenCount}.");
            Console.WriteLine($"  Vision encode: {tower.LastEncodeMs:F0} ms ({grid.Width}x{grid.Height} -> {grid.PatchColumns}x{grid.PatchRows} patches " +
                $"-> {rows} rows on {tower.Graph.Executor.GetType().Name})");
            var tensor = new Tensor(_allocator, DType.Float32, rows, Config.HiddenSize);
            try
            {
                tensor.SetElementsAsFloat(span);
                return tensor;
            }
            catch
            {
                tensor.Dispose();
                throw;
            }
        }

        /// <summary>The span rows of patches already processed (tests and probes; <see cref="EncodeImage"/> for an image file).</summary>
        internal float[] EncodePatches(float[] patches, int patchRows, int patchColumns)
            => (_tower ?? throw new InvalidOperationException(NoCompanion)).EncodeSpan(patches, patchRows, patchColumns);

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
            => DeepSeek41MultimodalPrompt.ProcessDeepSeek41History(context, this, history, inputTokens);

        // ---------------------------------------------------------------- image rows in the step

        /// <summary>The step's forward rows that came from the media queue (an image span, delimiters included).</summary>
        protected override bool StreamInputReadsMediaRows => true;

        /// <summary>The step's image rows, or null when it has none.</summary>
        private static bool[] ImageRows(GraphStep step) => step.InjectedRows is { } rows && Array.IndexOf(rows, true) >= 0 ? rows : null;

        private (GraphStep Step, int Layer, int Node) _lastSelectionBias;

        /// <summary>A step with image rows ranks each row's experts with its own bias: row 0 (text) or 1 (visual) of the layer's
        /// pair, gathered by the row's type ([E, rows]); text-only steps keep the text bias weight.</summary>
        protected override int EmitSelectionBias(GraphStep step, int layer, in ExpertRouter router)
        {
            if (ImageRows(step) is not { } images) return base.EmitSelectionBias(step, layer, router);
            if (ReferenceEquals(_lastSelectionBias.Step, step) && _lastSelectionBias.Layer == layer) return _lastSelectionBias.Node;
            string pair = _routerBiasPairs?[layer]
                ?? throw new InvalidOperationException($"{Family} layer {layer}: image rows need the vision companion's router biases (LoadVisionEncoder).");
            var types = new int[images.Length];
            for (int i = 0; i < types.Length; i++) types[i] = images[i] ? 1 : 0;
            int node = step.Op(GraphOp.GetRows, step.Weight(pair), step.InputI32(types, types.Length));   // [E, rows]
            _lastSelectionBias = (step, layer, node);
            return node;
        }

        /// <summary>The Engram gate's mask of a step with image rows: 0 on an image row, 1 elsewhere ([1, 1, rows]), or -1.</summary>
        private int EngramTextMask(GraphStep step)
        {
            if (ImageRows(step) is not { } images) return -1;
            var mask = new float[images.Length];
            for (int i = 0; i < mask.Length; i++) mask[i] = images[i] ? 0f : 1f;
            return step.InputF32(mask, 1, 1, mask.Length);
        }

        /// <summary>A decoder weight by name (tests: the router bias pairs).</summary>
        internal Tensor WeightForTests(string name) => _weights[name];

        public override void Dispose()
        {
            _tower?.Dispose();
            _tower = null;
            _imageProcessor = null;
            base.Dispose();
        }
    }

    /// <summary>What <see cref="DeepSeek41MultimodalPrompt"/> needs of a V4.1 model with image input: the legacy
    /// <see cref="DeepSeek41Model"/> and the runtime <see cref="DeepSeek41RuntimeModel"/>.</summary>
    internal interface IDeepSeek41Vision
    {
        bool IsVisionEncoderLoaded { get; }

        int ImageTokenId { get; }

        /// <summary>An image file's span rows [span, hidden] (the caller owns them).</summary>
        Tensor EncodeImage(string path);
    }
}
