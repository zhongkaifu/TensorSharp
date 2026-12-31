// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models
{
    /// <summary>The arithmetic of a prompt chunk's products with quantized weights on <c>ggml_metal</c>. Decode steps, verify windows and drafts
    /// never take the rounded ones.</summary>
    public enum PromptProducts
    {
        /// <summary><c>f16</c>: the rows of a product stay in floating point (half precision on an M5-class GPU).</summary>
        F16,

        /// <summary><c>int8</c>: the rows of a product are rounded to 8 bits, a scale for every 32 inputs, where the backend gains by it: the neural
        /// accelerators of an M5-class GPU multiply INT8 at twice the rate of halves. ggml-cuda and ggml-cpu round the rows of quantized
        /// products alike whatever this says.</summary>
        Int8,
    }

    /// <summary>
    /// The process-wide request for <c>--prompt-products f16|int8</c> (<see cref="PromptProducts"/>), on the CLI and the server and in a
    /// <c>--config</c> file. The hosts call <see cref="Set"/> once at start-up; a model captures <see cref="Current"/> when it is made. With nothing
    /// chosen a family runs its own default: int8 where the quality of its prompts was measured, f16 elsewhere. No environment variable.
    /// </summary>
    public static class PromptProductsConfig
    {
        /// <summary>The flag both hosts accept (a config file's <c>prompt-products</c> key).</summary>
        public const string Flag = "--prompt-products";

        private static volatile int _current = -1;
        // A test's own choice for the models it makes on its flow, ahead of the process-wide one (ForCurrentFlowInTests).
        private static readonly System.Threading.AsyncLocal<PromptProducts?> s_flow = new();

        /// <summary>The choice that models made now capture; null: none, so each family runs its default.</summary>
        public static PromptProducts? Current => s_flow.Value ?? (_current is var c and >= 0 ? (PromptProducts)c : null);

        /// <summary>Sets the choice for the models made from here on; null takes it back.</summary>
        public static void Set(PromptProducts? value) => _current = value is { } v ? (int)v : -1;

        /// <summary><c>f16</c> or <c>int8</c> (any case, surrounding blanks ignored).</summary>
        public static bool TryParse(string value, out PromptProducts products)
        {
            products = PromptProducts.F16;
            switch (value?.Trim().ToLowerInvariant())
            {
                case "f16": return true;
                case "int8": products = PromptProducts.Int8; return true;
                default: return false;
            }
        }

        /// <summary>The flag's spelling of <paramref name="value"/>.</summary>
        public static string Name(PromptProducts value) => value == PromptProducts.Int8 ? "int8" : "f16";

        /// <summary>The message a value outside <c>f16|int8</c> gets.</summary>
        public static string Refusal(string value) => $"Unknown {Flag} value '{value}'. Valid: f16, int8 (default: the model family's own).";

        /// <summary>A choice for the models made on the calling test's flow only; disposing restores the flow's previous one.</summary>
        internal static IDisposable ForCurrentFlowInTests(PromptProducts value)
        {
            PromptProducts? previous = s_flow.Value;
            s_flow.Value = value;
            return new FlowScope(previous);
        }

        private sealed class FlowScope(PromptProducts? previous) : IDisposable
        {
            public void Dispose() => s_flow.Value = previous;
        }
    }
}
