// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Threading.Tasks;

using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// Whose voice a recording has, as the vector the talker speaks with in place of one of the model's own voices': the speaker encoder in
    /// Sophon-Realtime's talker files (Qwen3-TTS's ECAPA-TDNN, arXiv 2005.07143), one graph program on the talker's executor.
    /// <list type="number">
    /// <item>The log of 128 Slaney mels (0 to 12 kHz) of the magnitudes of 1024-point spectra, 256 samples apart.</item>
    /// <item>A conv over 5 frames to 512 channels, then three residual blocks: a conv over 1 frame; eighths of the channels, each but the first
    /// through a dilated conv over 3 frames after the one before it is added (Res2Net); a conv over 1 frame; and a gate on each channel,
    /// made from the channels' means.</item>
    /// <item>The three blocks' outputs side by side through a conv to 1536 channels, their mean and deviation over the frames under an
    /// attention of each channel's own, and a projection to the talker's width.</item>
    /// </list>
    /// Maps are rows of channels ([C, frames]) and a convolution a gather of its taps and one product, as in the codec
    /// (<see cref="SophonCodecDecoder"/>); here the frames beyond an end are those before it, mirrored.
    /// </summary>
    internal sealed class SophonVoiceEncoder : IDisposable
    {
        public const int SampleRate = 24000;

        private const string Prefix = "speaker_encoder.", Output = Prefix + "fc.weight";
        private const string PoolingOfFrame = Prefix + "asp.tdnn.frame", PoolingOfClip = Prefix + "asp.tdnn.clip";
        private const int MelBins = 128, FftSize = 1024, Hop = 256, FirstTaps = 5, Taps = 3, Parts = 8, Blocks = 3;
        private const float LeastVariance = 1e-12f;

        private static readonly float[] s_filters = NemotronAudioPreprocessor.BuildSlaneyMelFilterBank(FftSize / 2 + 1, MelBins, SampleRate);

        private readonly NetworkWeights _weights;
        private readonly NetworkGraph _graph;

        private SophonVoiceEncoder(NetworkWeights weights, IGraphExecutor executor)
        {
            _weights = weights;
            _graph = new NetworkGraph(weights, executor, "sophon voice");
        }

        /// <summary>The fewest samples there is a voice in: a frame for each of the widest conv's mirrored ones.</summary>
        internal const int LeastSamples = FftSize + 8 * Hop;

        /// <summary>Whether a talker's file has the encoder.</summary>
        public static bool IsIn(GgufFile talker) => talker.Tensors.ContainsKey(Output);

        /// <summary>The encoder of <paramref name="talker"/> (<see cref="SophonCompanion.OpenTalker"/>).</summary>
        internal static SophonVoiceEncoder Load(GgufFile talker, IAllocator allocator, BackendType backend, IGraphExecutor executor = null)
        {
            ArgumentNullException.ThrowIfNull(talker);
            var weights = new NetworkWeights(allocator, backend);
            try
            {
                foreach (string name in talker.Tensors.Keys.Where(name => name.StartsWith(Prefix, StringComparison.Ordinal)))
                {
                    float[] values = SophonCompanion.ReadValues(talker, name, out long[] ne);
                    if (ne.Length == 1) weights.AddF32(name, values);
                    else if (name == Prefix + "asp.tdnn.conv.weight") AddPooling(weights, values, ne);
                    else weights.AddF32(name, SophonCodecDecoder.KernelAsMatrix(values, ne), ne[0] * ne[1], ne[2]);
                }
                return new SophonVoiceEncoder(weights, executor);
            }
            catch
            {
                weights.Dispose();
                throw;
            }
        }

        /// <summary>The attention reads a frame beside the clip's mean and deviation, which are the same beside every frame: their part of the
        /// product is made once.</summary>
        private static void AddPooling(NetworkWeights weights, float[] values, long[] ne)
        {
            long width = ne[1] / 3, rows = ne[2];
            if (ne[0] != 1 || width * 3 != ne[1]) throw new InvalidDataException("Sophon-Realtime's speaker encoder: the pooling's kernel");
            float[] frame = new float[width * rows], clip = new float[2 * width * rows];
            for (long r = 0; r < rows; r++)
            {
                Array.Copy(values, 3 * r * width, frame, r * width, width);
                Array.Copy(values, (3 * r + 1) * width, clip, 2 * r * width, 2 * width);
            }
            weights.AddF32(PoolingOfFrame, frame, width, rows);
            weights.AddF32(PoolingOfClip, clip, 2 * width, rows);
        }

        /// <summary>The voice in <paramref name="speech"/> (24 kHz).</summary>
        public float[] Encode(ReadOnlySpan<float> speech)
        {
            float[] mel = Features(speech, out int frames);
            return (float[])_graph.Run(b => b.Output(Emit(b, b.Input(mel, MelBins, frames))))[0].Clone();
        }

        // ================================================================ the spectrum

        /// <summary>The log-mel features, [frames][128].</summary>
        internal static float[] Features(ReadOnlySpan<float> speech, out int frames)
        {
            if (speech.Length < LeastSamples) throw new ArgumentException($"{speech.Length} samples are too few for a voice (at least {LeastSamples})", nameof(speech));
            const int Bins = FftSize / 2 + 1, Beyond = (FftSize - Hop) / 2;
            int count = speech.Length;
            var samples = new float[count + 2 * Beyond];
            speech.CopyTo(samples.AsSpan(Beyond));
            for (int i = 1; i <= Beyond; i++)
            {
                samples[Beyond - i] = speech[i];
                samples[Beyond + count - 1 + i] = speech[count - 1 - i];
            }
            int made = frames = (samples.Length - FftSize) / Hop + 1;
            var mel = new float[(long)made * MelBins];
            Parallel.For(0, made, () => (Spectrum: new Complex[FftSize], Sizes: new float[Bins]), (f, _, own) =>
            {
                for (int i = 0; i < FftSize; i++) own.Spectrum[i] = samples[f * Hop + i] * (0.5 - 0.5 * Math.Cos(2 * Math.PI * i / FftSize));
                NemotronAudioPreprocessor.FFTInPlace(own.Spectrum);
                for (int k = 0; k < Bins; k++)
                {
                    Complex c = own.Spectrum[k];
                    own.Sizes[k] = (float)Math.Sqrt(c.Real * c.Real + c.Imaginary * c.Imaginary + 1e-9);
                }
                for (int m = 0; m < MelBins; m++)
                    mel[(long)f * MelBins + m] = MathF.Log(MathF.Max(System.Numerics.Tensors.TensorPrimitives.Dot<float>(own.Sizes, s_filters.AsSpan(m * Bins, Bins)), 1e-5f));
                return own;
            }, _ => { });
            return mel;
        }

        // ================================================================ the network

        private NetValue Emit(NetworkBuilder b, NetValue mel)
        {
            NetValue x = Conv(b, mel, "blocks.0", FirstTaps, 1), blocks = default;
            for (int i = 1; i <= Blocks; i++)
            {
                x = Block(b, x, $"blocks.{i}.", i + 1);
                blocks = i == 1 ? x : b.Concat(blocks, x, 0);
            }
            return Pool(b, Conv(b, blocks, "mfa", 1, 1));
        }

        private static NetValue Block(NetworkBuilder b, NetValue x, string name, int dilation)
        {
            NetValue h = Conv(b, x, name + "tdnn1", 1, 1);
            long width = h.Ne0 / Parts;
            NetValue all = b.Cont(b.Columns(h, 0, width)), last = default;
            for (int i = 1; i < Parts; i++)
            {
                NetValue part = b.Cont(b.Columns(h, i * width, width));
                last = Conv(b, i == 1 ? part : b.Add(part, last), $"{name}res2net_block.blocks.{i - 1}", Taps, dilation);
                all = b.Concat(all, last, 0);
            }
            h = Conv(b, all, name + "tdnn2", 1, 1);
            NetValue gate = b.Sigmoid(Linear(b, b.Relu(Linear(b, Mean(b, h), name + "se_block.conv1")), name + "se_block.conv2"));
            return b.Add(b.Mul(h, gate), x);
        }

        /// <summary>A conv over <paramref name="taps"/> frames, <paramref name="dilation"/> apart, and its ReLU.</summary>
        private static NetValue Conv(NetworkBuilder b, NetValue x, string name, int taps, int dilation)
        {
            long channels = x.Ne0;
            int frames = checked((int)x.Ne1), beyond = taps / 2 * dilation;
            if (taps > 1)
            {
                var from = new int[taps * frames];
                for (int f = 0; f < frames; f++)
                    for (int t = 0; t < taps; t++)
                    {
                        int at = Math.Abs(f - beyond + t * dilation);
                        from[f * taps + t] = at < frames ? at : 2 * (frames - 1) - at;
                    }
                x = b.Reshape(b.GetRows(x, b.InputI32(from)), taps * channels, frames);
            }
            return b.Relu(Linear(b, x, name + ".conv"));
        }

        private static NetValue Linear(NetworkBuilder b, NetValue x, string name) => b.Linear(x, Prefix + name + ".weight", Prefix + name + ".bias");

        /// <summary>Each channel's mean over the frames, or its sum under <paramref name="weights"/>: [C, 1].</summary>
        private static NetValue Mean(NetworkBuilder b, NetValue x, NetValue weights = default)
            => b.Reshape(weights.Valid ? b.SumRows(b.Transpose(b.Mul(x, weights))) : b.Scale(b.SumRows(b.Transpose(x)), 1f / x.Ne1), x.Ne0, 1);

        /// <summary>Each channel's mean and deviation over the frames: [2 C, 1].</summary>
        private static NetValue Statistics(NetworkBuilder b, NetValue x, NetValue weights = default)
        {
            NetValue mean = Mean(b, x, weights), off = b.Sub(x, mean);
            return b.Concat(mean, b.Sqrt(b.Clamp(Mean(b, b.Mul(off, off), weights), LeastVariance, float.PositiveInfinity)), 0);
        }

        private static NetValue Pool(NetworkBuilder b, NetValue x)
        {
            NetValue heard = b.Add(b.Linear(x, PoolingOfFrame, Prefix + "asp.tdnn.conv.bias"), b.Linear(Statistics(b, x), PoolingOfClip));
            NetValue asked = Linear(b, b.Tanh(b.Relu(heard)), "asp.conv");
            return Linear(b, Statistics(b, x, b.Cont(b.Transpose(b.SoftMax(b.Transpose(asked))))), "fc");
        }

        public void Dispose()
        {
            _graph.Dispose();
            _weights.Dispose();
        }
    }
}
