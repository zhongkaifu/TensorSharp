// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#nullable enable
using System;
using System.Collections.Generic;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// What a diffusion model (Qwen-Image-2.1, MiniMax-H3, MiniMax-H3-Image, LTX 2.5, Wan) is loaded with besides its weights
    /// and placement (D04: model-instance scope): the companion files it pairs with, the checkpoint declaration, its LoRA
    /// plug-ins, and the defaults its requests fall back to. A host resolves it once from its input channels - command line
    /// flags first, then the process environment (<see cref="FromEnvironment"/>), then the defaults - and hands it to the
    /// loader (<c>ModelBase.Create</c>, <see cref="Architecture.ModelCreateContext.Diffusion"/>); the model keeps it as its
    /// snapshot (<c>ModelBase.DiffusionOptions</c>) and reads nothing of it from the environment afterwards, so a variable
    /// changed after a load applies to the next load only. A model constructed without one (a direct constructor call, the
    /// compatibility <c>ModelBase.Create</c> overload) reads the environment once, when it is constructed.
    /// <para>The values are kept as given: each family resolves and checks them at load as it did when it read the variables
    /// (a missing named companion is refused, or falls back to the directory scan, as before), and the request defaults are
    /// checked where they always were (an unknown <see cref="EditNoise"/> fails each image request).</para>
    /// </summary>
    public sealed record DiffusionLoadOptions
    {
        public const string QwenImageVaeVariable = "TS_QWEN_IMAGE_VAE";
        public const string QwenImageTextEncoderVariable = "TS_QWEN_IMAGE_TE";
        public const string QwenImageMmprojVariable = "TS_QWEN_IMAGE_MMPROJ";
        public const string RetiredQwenImageLoraVariable = "TS_QWEN_IMAGE_LORA";
        public const string VideoTextEncoderVariable = "TS_VIDEO_TEXT_ENCODER";
        public const string VideoVaeVariable = "TS_VIDEO_VAE";
        public const string VideoAudioVaeVariable = "TS_VIDEO_AUDIO_VAE";
        public const string VideoUpscalerVariable = "TS_VIDEO_UPSCALER";
        public const string VideoDiffusionVaeVariable = "TS_VIDEO_DIFFUSION_VAE";
        public const string VideoDit2Variable = "TS_VIDEO_DIT2";
        public const string VideoTokenizerVariable = "TS_VIDEO_TOKENIZER";
        public const string Ltx25IngredientsLoraVariable = "TS_LTX25_INGREDIENTS_LORA";
        public const string DefaultImageWidthVariable = "TS_QWEN_IMAGE_WIDTH";
        public const string DefaultImageHeightVariable = "TS_QWEN_IMAGE_HEIGHT";
        public const string EditNoiseVariable = "TS_QWEN21_EDIT_NOISE";
        public const string CpuMemoryCheckVariable = "TS_QWEN_IMAGE_CPU_MEMORY_CHECK";

        /// <summary>Nothing named: every companion is found beside the model, no LoRA plug-in, the automatic image size.</summary>
        public static DiffusionLoadOptions Default { get; } = new();

        // ---- companions (null or blank: the family's own search beside the model file)

        /// <summary>Qwen-Image-2.1's VAE (<c>--qwen-image-vae</c>, <see cref="QwenImageVaeVariable"/>).</summary>
        public string? QwenImageVae { get; init; }

        /// <summary>Qwen-Image-2.1's Qwen3-VL-8B text encoder GGUF (<c>--qwen-image-vl</c>, <see cref="QwenImageTextEncoderVariable"/>).</summary>
        public string? QwenImageTextEncoder { get; init; }

        /// <summary>Qwen-Image-2.1's vision projector (<c>--qwen-image-mmproj</c>, <see cref="QwenImageMmprojVariable"/>).</summary>
        public string? QwenImageMmproj { get; init; }

        /// <summary>Which Qwen-Image-2.1 checkpoint the transformer is (<c>--qwen-image-variant</c>,
        /// <see cref="QwenImageVariantFlag.EnvironmentVariable"/>), as given; null: assumed from the file name.</summary>
        public string? QwenImageVariant { get; init; }

        /// <summary><see cref="RetiredQwenImageLoraVariable"/>, which a Qwen-Image-2.1 load refuses by name.</summary>
        public string? RetiredQwenImageLora { get; init; }

        /// <summary>A video or MiniMax-H3(-Image) text encoder (<c>--video-text-encoder</c>, <see cref="VideoTextEncoderVariable"/>).</summary>
        public string? VideoTextEncoder { get; init; }

        /// <summary>A video VAE, or MiniMax-H3-Image's image VAE (<c>--video-vae</c>, <see cref="VideoVaeVariable"/>).</summary>
        public string? VideoVae { get; init; }

        /// <summary>The audio VAE of a model that generates sound (<c>--audio-vae</c>, <see cref="VideoAudioVaeVariable"/>).</summary>
        public string? VideoAudioVae { get; init; }

        /// <summary>LTX 2.5's x2 latent upscaler (<c>--video-upscaler</c>, <see cref="VideoUpscalerVariable"/>).</summary>
        public string? VideoUpscaler { get; init; }

        /// <summary>LTX 2.5's opt-in diffusion video decoder (<c>--video-diffusion-vae</c>, <see cref="VideoDiffusionVaeVariable"/>).</summary>
        public string? VideoDiffusionVae { get; init; }

        /// <summary>Wan 2.2 A14B's second expert (<c>--video-dit2</c>, <see cref="VideoDit2Variable"/>).</summary>
        public string? VideoDit2 { get; init; }

        /// <summary>The folder (or a file in it) of MiniMax-H3's tokenizer files (<see cref="VideoTokenizerVariable"/>).</summary>
        public string? VideoTokenizer { get; init; }

        /// <summary>LTX 2.5's Ingredients reference adapter (<see cref="Ltx25IngredientsLoraVariable"/>); null: the conventional
        /// file beside the checkpoint.</summary>
        public string? Ltx25IngredientsLora { get; init; }

        // ---- LoRA plug-ins

        /// <summary>The LoRA plug-ins (<c>--lora</c>, <see cref="LoraCliFlags.EnvironmentVariable"/>), each family applying only
        /// its own; empty for none.</summary>
        public IReadOnlyList<LoraSpec> Loras { get; init; } = Array.Empty<LoraSpec>();

        /// <summary>Why the environment's plug-in list could not be read (<see cref="FromEnvironment"/>), or null. A family that
        /// takes plug-ins refuses its load with it (<see cref="ReadLoras"/>), as it refused the variable; other loads ignore it.</summary>
        private string? LorasError { get; init; }

        // ---- request defaults

        /// <summary>The default image width for a Qwen-Image-2.1 request that names neither a size nor an area (the server's
        /// <c>--width</c>, <see cref="DefaultImageWidthVariable"/>), as given; both sides are needed, and the canvas snaps or
        /// ignores (with a warning) a value it cannot use as given.</summary>
        public string? DefaultImageWidth { get; init; }

        /// <inheritdoc cref="DefaultImageWidth"/>
        public string? DefaultImageHeight { get; init; }

        /// <summary>Qwen-Image-2.1's edit noise (<see cref="EditNoiseVariable"/>): <c>references</c> (null: the default) or
        /// <c>seed</c>; another value fails each image request, as the variable did.</summary>
        public string? EditNoise { get; init; }

        /// <summary>Whether Qwen-Image-2.1 on the pure-C# cpu backend refuses a size that does not fit in memory
        /// (<see cref="CpuMemoryCheckVariable"/>, off only at <c>0</c>).</summary>
        public bool CpuMemoryCheck { get; init; } = true;

        /// <summary>The options the process environment describes (the compatibility input channel: what a host without its
        /// own flags, or a model constructed directly, gets). Reads every variable once and throws for none of them.</summary>
        public static DiffusionLoadOptions FromEnvironment()
        {
            static string? Read(string name) => Environment.GetEnvironmentVariable(name);
            IReadOnlyList<LoraSpec> loras = Array.Empty<LoraSpec>();
            string? lorasError = null;
            try
            {
                loras = LoraCliFlags.FromJson(Read(LoraCliFlags.EnvironmentVariable));
            }
            catch (ArgumentException e)
            {
                lorasError = e.Message;
            }
            return new DiffusionLoadOptions
            {
                QwenImageVae = Read(QwenImageVaeVariable),
                QwenImageTextEncoder = Read(QwenImageTextEncoderVariable),
                QwenImageMmproj = Read(QwenImageMmprojVariable),
                QwenImageVariant = Read(QwenImageVariantFlag.EnvironmentVariable),
                RetiredQwenImageLora = Read(RetiredQwenImageLoraVariable),
                VideoTextEncoder = Read(VideoTextEncoderVariable),
                VideoVae = Read(VideoVaeVariable),
                VideoAudioVae = Read(VideoAudioVaeVariable),
                VideoUpscaler = Read(VideoUpscalerVariable),
                VideoDiffusionVae = Read(VideoDiffusionVaeVariable),
                VideoDit2 = Read(VideoDit2Variable),
                VideoTokenizer = Read(VideoTokenizerVariable),
                Ltx25IngredientsLora = Read(Ltx25IngredientsLoraVariable),
                Loras = loras,
                LorasError = lorasError,
                DefaultImageWidth = Read(DefaultImageWidthVariable),
                DefaultImageHeight = Read(DefaultImageHeightVariable),
                EditNoise = Read(EditNoiseVariable),
                CpuMemoryCheck = Read(CpuMemoryCheckVariable) != "0",
            };
        }

        /// <summary>These options with the setting <paramref name="variable"/> carries (one of the variables
        /// <see cref="FromEnvironment"/> reads) set to <paramref name="value"/>, as <see cref="FromEnvironment"/> would read it:
        /// how a host applies a flag that stands for a variable.</summary>
        /// <exception cref="ArgumentException"><paramref name="variable"/> is not one of them, or a LoRA list is not the
        /// variable's JSON.</exception>
        public DiffusionLoadOptions With(string variable, string? value) => variable switch
        {
            LoraCliFlags.EnvironmentVariable => WithLoras(LoraCliFlags.FromJson(value)),
            QwenImageVaeVariable => this with { QwenImageVae = value },
            QwenImageTextEncoderVariable => this with { QwenImageTextEncoder = value },
            QwenImageMmprojVariable => this with { QwenImageMmproj = value },
            QwenImageVariantFlag.EnvironmentVariable => this with { QwenImageVariant = value },
            RetiredQwenImageLoraVariable => this with { RetiredQwenImageLora = value },
            VideoTextEncoderVariable => this with { VideoTextEncoder = value },
            VideoVaeVariable => this with { VideoVae = value },
            VideoAudioVaeVariable => this with { VideoAudioVae = value },
            VideoUpscalerVariable => this with { VideoUpscaler = value },
            VideoDiffusionVaeVariable => this with { VideoDiffusionVae = value },
            VideoDit2Variable => this with { VideoDit2 = value },
            VideoTokenizerVariable => this with { VideoTokenizer = value },
            Ltx25IngredientsLoraVariable => this with { Ltx25IngredientsLora = value },
            DefaultImageWidthVariable => this with { DefaultImageWidth = value },
            DefaultImageHeightVariable => this with { DefaultImageHeight = value },
            EditNoiseVariable => this with { EditNoise = value },
            CpuMemoryCheckVariable => this with { CpuMemoryCheck = value != "0" },
            _ => throw new ArgumentException($"{variable} is not a diffusion load option.", nameof(variable)),
        };

        /// <summary>These options with <paramref name="loras"/> as the plug-ins (a host's <c>--lora</c> flags replace the
        /// environment's list, unreadable or not).</summary>
        public DiffusionLoadOptions WithLoras(IReadOnlyList<LoraSpec> loras) =>
            this with { Loras = loras ?? throw new ArgumentNullException(nameof(loras)), LorasError = null };

        /// <summary>The LoRA plug-ins; throws the <see cref="ArgumentException"/> the environment's list gave when it could not be
        /// read (the message <see cref="LoraCliFlags.FromJson"/> gives).</summary>
        public IReadOnlyList<LoraSpec> ReadLoras() => LorasError == null ? Loras : throw new ArgumentException(LorasError);

        /// <summary>The variables <see cref="FromEnvironment"/> reads with the values these options would publish for them
        /// (null: unset), for an integration that still reads them from the process environment.</summary>
        public IReadOnlyDictionary<string, string?> ToEnvironment() => new Dictionary<string, string?>(StringComparer.Ordinal)
        {
            [QwenImageVaeVariable] = QwenImageVae,
            [QwenImageTextEncoderVariable] = QwenImageTextEncoder,
            [QwenImageMmprojVariable] = QwenImageMmproj,
            [QwenImageVariantFlag.EnvironmentVariable] = QwenImageVariant,
            [RetiredQwenImageLoraVariable] = RetiredQwenImageLora,
            [VideoTextEncoderVariable] = VideoTextEncoder,
            [VideoVaeVariable] = VideoVae,
            [VideoAudioVaeVariable] = VideoAudioVae,
            [VideoUpscalerVariable] = VideoUpscaler,
            [VideoDiffusionVaeVariable] = VideoDiffusionVae,
            [VideoDit2Variable] = VideoDit2,
            [VideoTokenizerVariable] = VideoTokenizer,
            [Ltx25IngredientsLoraVariable] = Ltx25IngredientsLora,
            [LoraCliFlags.EnvironmentVariable] = LorasError != null ? null : Loras.Count == 0 ? null : LoraCliFlags.ToJson(Loras),
            [DefaultImageWidthVariable] = DefaultImageWidth,
            [DefaultImageHeightVariable] = DefaultImageHeight,
            [EditNoiseVariable] = EditNoise,
            [CpuMemoryCheckVariable] = CpuMemoryCheck ? null : "0",
        };
    }
}
