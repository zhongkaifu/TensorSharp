// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Globalization;

namespace TensorSharp.Models
{
    /// <summary>
    /// The context window a model is given: <c>--max-context &lt;N&gt;</c> on TensorSharp.Server.Host and TensorSharp.Cli,
    /// the command-line spelling of the <c>MAX_CONTEXT</c> environment variable (as <c>--max-tokens</c> is of
    /// <c>MAX_TOKENS</c>). Both mean the same thing: a hard limit, honoured when the caches fit and refused with the numbers
    /// when they do not; left unset, the length the GGUF advertises is a ceiling the loader may cap to what the devices hold
    /// (<see cref="ModelBase.ReadConfiguredContextOverride"/>).
    ///
    /// <para>
    /// The hosts publish the flag's value as <c>MAX_CONTEXT</c> before any model loads, so every loader, managed and native,
    /// keeps reading the one variable it reads today; the flag wins over an inherited value. Before the flag existed the
    /// window could only be set through the environment, which a PC Watch comparison of five engines (2026-12-14) singled
    /// out: the others take <c>--ctx-size</c> / <c>--context</c> on their command line.
    /// </para>
    /// </summary>
    public static class ContextWindowOption
    {
        /// <summary>The flag both hosts accept.</summary>
        public const string Flag = "--max-context";

        /// <summary>The environment variable the flag publishes, and the one the loaders read.</summary>
        public const string EnvironmentVariable = "MAX_CONTEXT";

        /// <summary>A positive number of tokens (invariant culture), as <c>MAX_CONTEXT</c> takes.</summary>
        public static bool TryParse(string? value, out int tokens)
        {
            if (int.TryParse(value?.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out tokens) && tokens > 0)
                return true;
            tokens = 0;
            return false;
        }

        /// <summary>The refusal for a value that is not a positive number of tokens.</summary>
        public static string InvalidValueMessage(string? value) =>
            $"Invalid {Flag} value '{value}'. Expected a positive number of tokens (the context window, as {EnvironmentVariable} takes).";

        /// <summary>The value to publish as <see cref="EnvironmentVariable"/>.</summary>
        public static string Format(int tokens) => tokens.ToString(CultureInfo.InvariantCulture);
    }
}
